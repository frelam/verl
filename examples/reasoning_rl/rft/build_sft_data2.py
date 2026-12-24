#!/usr/bin/env python3
"""Build RFT SFT parquet from s70 sampler output (+ c<=2 resample rounds + verified rewrites).

Selection rule:
  * Prompts outside the extra-rounds list: inverse-success-rate rule
        k = clip( ceil(A / p), 1, k_max, c )   with p = c / n, A = 2
    (easy prompts keep 2-4; low-success keep all correct).
  * Prompts in --extra-ids (the c<=2 resampled rounds; user request 2026-12-22):
    "keep as many correct samples as possible, at most 6 distinct correct traces per prompt"
        k = min(c, --extra-cap)  (default 6), distinct by output signature.
  * rank: penalized score desc, then shorter output asc.
  * extra rounds merged: original n=16 samples, round B (16..79), round C (80..143) and
    strong-model rewrite rows (verified only, taken from --extra-samples jsonl).

Outputs: rft/s70_sft_train.parquet, rft/s70_sft_val.parquet (messages: user, assistant).
"""
import argparse, collections, math, json, os, random

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"


def prompt_key(r):
    return (int(r["prompt_i"]), str(r.get("task_id") or ""))


def keep_count(c, n, A, k_max, scale=16.0):
    if c <= 0 or n <= 0:
        return 0
    p = c / float(n)
    k = math.ceil(A / p)
    k = max(1, min(int(k), k_max, c))
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", default=[os.path.join(ROOT, "rft/s70_samples_n16.jsonl")])
    ap.add_argument("--extra-samples", nargs="+", default=[],
                    help="extra jsonl (round B/C, rewrites) merged into the pool")
    ap.add_argument("--extra-ids", default="",
                    help="JSON list of prompt_i that use the per-prompt cap (c<=2 rounds)")
    ap.add_argument("--extra-cap", type=int, default=6,
                    help="max distinct correct traces per prompt for --extra-ids prompts")
    ap.add_argument("--out-train", default=os.path.join(ROOT, "rft/s70_sft_train.parquet"))
    ap.add_argument("--out-val", default=os.path.join(ROOT, "rft/s70_sft_val.parquet"))
    ap.add_argument("--A", type=float, default=2.0, help="numerator of the A/success_rate rule")
    ap.add_argument("--k-max", type=int, default=16, help="safety cap of kept traces per prompt")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--filter-log", default="", help="filter_reasoning.py jsonl; REJECT pairs dropped (comma-sep ok)")
    ap.add_argument("--prompts-file", default="", help="extra self-describing prompt jsonl (e.g. hard_prompts.jsonl)")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    import glob

    prompts = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data/opd_merge_m_math_inf/shard/part-*.parquet"))):
        t = pq.read_table(f, columns=["prompt"])
        for row in t.to_pylist():
            prompts[len(prompts)] = row["prompt"][0]["content"] if isinstance(row["prompt"], list) else row["prompt"]
    hp = os.path.join(ROOT, "rft/hard_prompts.jsonl")
    if os.path.exists(hp):
        for l in open(hp):
            l = l.strip()
            if l:
                try:
                    r = json.loads(l)
                    prompts[int(r["prompt_i"])] = r["prompt"]
                except Exception:
                    pass

    by_prompt = collections.defaultdict(dict)  # key -> sample_id -> row (dedupe)
    for path in list(args.samples) + list(args.extra_samples):
        if not os.path.exists(path):
            print(f"[build_rft] skip missing {path}")
            continue
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "src_sample" in r:  # rewrite row -> explicit sample slot, verified only
                    if not r.get("verified"):
                        continue
                    r = {"prompt_i": r["prompt_i"], "sample": int(r["src_sample"]) + 1000,
                         "task_id": r.get("task_id", ""), "source": r.get("source", ""),
                         "output": r.get("rewrite") or "", "score": r.get("score"),
                         "base_score": r.get("base_score")}
                sid = int(r.get("sample", -1))
                kk = prompt_key(r)
                by_prompt[kk][sid] = r
    by_prompt = {k: list(v.values()) for k, v in by_prompt.items()}

    extra_ids = set(int(x) for x in json.load(open(args.extra_ids))) if args.extra_ids else set()

    # strong-model reasoning filter: drop traces whose reasoning was judged obviously wrong
    rejected = set()
    if args.filter_log and os.path.exists(args.filter_log):
        for l in open(args.filter_log):
            try:
                f = json.loads(l)
            except Exception:
                continue
            if f.get("verdict") == "REJECT":
                rejected.add((int(f["prompt_i"]), int(f["sample"])))
    print(f"[build_rft] reasoning-filter rejected pairs={len(rejected)}")

    prompts_with = 0
    prompts_allwrong = 0
    records = []
    rate_bucket = collections.defaultdict(lambda: [0, 0, 0])
    for key in sorted(by_prompt):
        rows = by_prompt[key]
        prompt_i = key[0]
        prompt_txt = prompts.get(prompt_i)
        if prompt_txt is None:
            continue
        rows = [r for r in rows if r.get("score") is not None]
        n_eff = len(rows)
        correct = [r for r in rows if (r.get("base_score") is not None and float(r["base_score"]) > 0.5)
                   and r.get("output") and "</think>" in r["output"]
                   and (prompt_i, int(r.get("sample", -1))) not in rejected]
        c = len(correct)
        if c == 0 or n_eff == 0:
            prompts_allwrong += 1
            continue
        prompts_with += 1
        if prompt_i in extra_ids:
            k = min(c, args.extra_cap)
        else:
            k = keep_count(c, n_eff, args.A, args.k_max)
        b = f"{int(100 * c / n_eff) // 10 * 10}-{int(100 * c / n_eff) // 10 * 10 + 10}%"
        rate_bucket[b][0] += 1
        rate_bucket[b][1] += c

        correct.sort(key=lambda r: (-float(r["score"]), len(r["output"])))
        seen = set()
        picked = []
        for r in correct:
            sig = r["output"][:200]
            if sig in seen:
                continue
            seen.add(sig)
            picked.append(r)
            if len(picked) >= k:
                break
        rate_bucket[b][2] += len(picked)
        for r in picked:
            records.append({
                "prompt_i": prompt_i,
                "sample": int(r.get("sample", -1)),
                "task_id": str(r.get("task_id") or ""),
                "source": str(r.get("source") or ""),
                "score": float(r["score"]),
                "base_score": float(r["base_score"]),
                "length_chars": int(r.get("chars") or len(r["output"])),
                "messages": [
                    {"role": "user", "content": prompt_txt},
                    {"role": "assistant", "content": r["output"]},
                ],
            })

    rng = random.Random(args.seed)
    uids = sorted({r["prompt_i"] for r in records})
    rng.shuffle(uids)
    n_val = max(1, int(round(len(uids) * args.val_frac)))
    val_uids = set(uids[:n_val])
    train = [r for r in records if r["prompt_i"] not in val_uids]
    val = [r for r in records if r["prompt_i"] in val_uids]

    os.makedirs(os.path.dirname(args.out_train), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train), args.out_train)
    pq.write_table(pa.Table.from_pylist(val), args.out_val)

    per_prompt = collections.Counter(r["prompt_i"] for r in records)
    print(f"[build_rft] prompts_total={len(by_prompt)} usable={prompts_with} allwrong={prompts_allwrong} "
          f"A={args.A} k_max={args.k_max} extra_ids={len(extra_ids)} extra_cap={args.extra_cap}")
    print(f"[build_rft] traces_train={len(train)} traces_val={len(val)} protocols_train={len(uids)-n_val} prompts_val={n_val}")
    print(f"[build_rft] kept-per-prompt dist={dict(sorted(collections.Counter(per_prompt.values()).items()))}")
    print("[build_rft] success-rate bucket -> prompts / total_correct / kept:")
    for b in sorted(rate_bucket):
        p_, c_, k_ = rate_bucket[b]
        print(f"[build_rft]   {b:8s} prompts={p_:4d} correct={c_:5d} kept={k_:5d} keep_ratio={k_/max(1,c_):.2f}")
    print(f"[build_rft] writes: {args.out_train} {args.out_val}")


if __name__ == "__main__":
    main()
