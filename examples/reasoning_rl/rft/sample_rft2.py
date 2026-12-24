#!/usr/bin/env python3
"""RFT sampling v2 for the s70 checkpoint: HTTP generation in threads, scoring in
separate processes with per-item timeout + worker restart (a pathological response
can wedge sympy/math_verify; v1 hung at 05:49 on such a sample).

Same output schema as sample_rft.py (resumable by (prompt_i, sample)).
"""
import argparse, collections, glob, json, os, queue, threading, time, urllib.request
import multiprocessing as mp

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
URL = "http://127.0.0.1:8300/v1/chat/completions"
MODEL = "s70"
MAX_MODEL_LEN = 36864
MAX_TOKENS = 32768
SCORE_TIMEOUT_S = 240.0
N_SCORERS = 24


def load_prompts(prompts_file=""):
    """Load prompt pool. Default = the opd_merge_m_math_inf shards; with --prompts-file, load a
    self-describing jsonl written by prepare_hard_prompts.py (prompt_i, prompt, gt, data_source,
    extra_info, task_id, source) so the earlier hard dataset can flow through the same sampler."""
    if prompts_file:
        prompts = []
        import json as _json
        with open(prompts_file) as fh:
            for l in fh:
                l = l.strip()
                if not l:
                    continue
                r = _json.loads(l)
                prompts.append({"prompt_i": int(r["prompt_i"]), "prompt": r["prompt"], "gt": r.get("gt"),
                                "data_source": r.get("data_source") or "reason",
                                "extra_info": r.get("extra_info") or {},
                                "task_id": r.get("task_id") or "", "source": r.get("source") or ""})
        return prompts
    import pyarrow.parquet as pq
    prompts = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data/opd_merge_m_math_inf/shard/part-*.parquet"))):
        t = pq.read_table(f, columns=["prompt", "reward_model", "data_source", "extra_info"])
        for row in t.to_pylist():
            pr = row["prompt"][0]["content"] if isinstance(row["prompt"], list) else row["prompt"]
            gt = (row.get("reward_model") or {}).get("ground_truth")
            ei = row.get("extra_info") or {}
            prompts.append({"prompt_i": len(prompts), "prompt": pr, "gt": gt,
                            "data_source": row.get("data_source") or "reason",
                            "extra_info": ei, "task_id": ei.get("task_id", ""),
                            "source": ei.get("orig_data_source", "")})
    return prompts


def make_scorer(in_q, out_q):
    """Child process entry: loop scoring items from in_q, put results on out_q."""
    import sys
    sys.path.insert(0, "/opt/huawei/dataset/lhy/reasoning_RL")
    from rft.score_worker import score_loop
    score_loop(in_q, out_q)


def spawn_scorer(ctx):
    in_q = ctx.Queue()
    out_q = ctx.Queue()
    p = ctx.Process(target=make_scorer, args=(in_q, out_q), daemon=False)
    p.start()
    return {"proc": p, "in": in_q, "out": out_q, "pending": None, "since": 0.0}


def kill_scorer(w):
    try:
        w["proc"].kill()
    except Exception:
        pass
    try:
        w["proc"].join(timeout=5)
    except Exception:
        pass
    for q in (w["in"], w["out"]):
        try:
            while True:
                q.get_nowait()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "rft/s70_samples_n16.jsonl"))
    ap.add_argument("--concurrency", type=int, default=384)
    ap.add_argument("--scorers", type=int, default=N_SCORERS)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--prompt-ids", default="", help="JSON file with a list of prompt_i to sample (extra round)")
    ap.add_argument("--prompt-id-key", default="", help="key inside the JSON file holding the list (default: expect a list)")
    ap.add_argument("--sample-offset", type=int, default=0,
                    help="added to the sample index so a 2nd round does not collide with round-1 keys")
    ap.add_argument("--prompts-file", default="",
                    help="optional self-describing prompt jsonl (e.g. rft/hard_prompts.jsonl)")
    args = ap.parse_args()

    prompts = load_prompts(args.prompts_file)
    if args.prompt_ids:
        ids_sel = json.load(open(args.prompt_ids))
        if isinstance(ids_sel, dict):
            ids_sel = ids_sel[args.prompt_id_key]
        keep = set(int(x) for x in ids_sel)
        prompts = [p for p in prompts if p["prompt_i"] in keep]
    if args.max_prompts:
        prompts = prompts[:args.max_prompts]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "eval_ckpts/mixed_rl_s70_hf"), trust_remote_code=True)
    for p in prompts:
        ids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True,
                                      add_generation_prompt=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        p["prompt_tokens"] = len(ids)

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(l); done.add(f"{r['prompt_i']}:{r['sample']}")
            except Exception:
                pass
    tasks = []
    for p in prompts:
        for s in range(args.sample_offset, args.sample_offset + args.n):
            k = f"{p['prompt_i']}:{s}"
            if k not in done:
                q = dict(p); q["sample"] = s; tasks.append(q)
    total_todo = len(tasks)
    print(f"[rft2] prompts={len(prompts)} n={args.n} already_done={len(done)} todo={total_todo} "
          f"concurrency={args.concurrency} scorers={args.scorers}", flush=True)
    if not tasks:
        return
    out_f = open(args.out, "a", encoding="utf-8")
    gen_q = queue.Queue(maxsize=args.concurrency * 2)
    stop = threading.Event()

    def gen_worker():
        while not stop.is_set():
            try:
                p = gen_q.get(timeout=1)
            except queue.Empty:
                continue
            if p is None:
                return
            prompt_tokens = p.get("prompt_tokens", 0)
            max_tok = min(MAX_TOKENS, MAX_MODEL_LEN - prompt_tokens - 16)
            payload = {"model": MODEL, "messages": [{"role": "user", "content": p["prompt"]}],
                       "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tok}
            t0 = time.time()
            out = None; usage = {}; err = ""
            for attempt in range(4):
                try:
                    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=1800) as resp:
                        r = json.loads(resp.read().decode())
                    out = r["choices"][0]["message"].get("content") or ""
                    usage = r.get("usage") or {}
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    time.sleep(5 * (attempt + 1))
            p["_out"] = out; p["_usage"] = usage; p["_secs"] = round(time.time() - t0, 1)
            p["_err"] = err if out is None else ""
            res_q.put(p)

    # feeder: push tasks to gen_q
    def feeder():
        for t in tasks:
            if stop.is_set():
                return
            gen_q.put(t)

    threads = [threading.Thread(target=gen_worker, daemon=True) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    threading.Thread(target=feeder, daemon=True).start()

    res_q = queue.Queue()
    ctx = mp.get_context("spawn")
    workers = [spawn_scorer(ctx) for _ in range(args.scorers)]
    n_done = 0; n_err = 0; n_timeout = 0; t_start = time.time(); last_report = t_start
    scored_q = collections.deque()  # not needed; results come back via worker out queues
    pending_results = {}  # key -> dict (scored, waiting to write) not needed: write directly
    while n_done < total_todo:
        # dispatch generated items to idle scorers
        while True:
            try:
                item = res_q.get_nowait()
            except queue.Empty:
                break
            idle = [w for w in workers if w["pending"] is None]
            if not idle:
                scored_q.append(item)  # stash
                continue
            w = idle[0]
            key = f"{item['prompt_i']}:{item['sample']}"
            w["pending"] = item; w["since"] = time.time()
            w["in"].put((key, item["data_source"], item["_out"] or "", item["gt"], item["extra_info"]))
        # rotate stashed
        while scored_q:
            item = scored_q.popleft()
            idle = [w for w in workers if w["pending"] is None]
            if not idle:
                scored_q.appendleft(item); break
            w = idle[0]
            key = f"{item['prompt_i']}:{item['sample']}"
            w["pending"] = item; w["since"] = time.time()
            w["in"].put((key, item["data_source"], item["_out"] or "", item["gt"], item["extra_info"]))
        # collect results
        got_any = False
        for idx, w in enumerate(workers):
            if w["pending"] is None:
                continue
            try:
                key, sc = w["out"].get_nowait()
                got_any = True
            except queue.Empty:
                if time.time() - w["since"] > SCORE_TIMEOUT_S:
                    item = w["pending"]
                    n_timeout += 1
                    rec = {"prompt_i": item["prompt_i"], "sample": item["sample"], "task_id": item["task_id"],
                           "source": item["source"], "gt": str(item["gt"]), "score": None, "base_score": None,
                           "length_penalty": None, "length_target": None, "ok": False,
                           "chars": len(item.get("_out") or ""), "secs": item.get("_secs", 0),
                           "completion_tokens": (item.get("_usage") or {}).get("completion_tokens"),
                           "error": f"score_timeout>{SCORE_TIMEOUT_S:.0f}s", "output": item.get("_out") or ""}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); out_f.flush()
                    n_done += 1
                    print(f"[rft2] worker {idx} score timeout on {key}, restarting scorer", flush=True)
                    kill_scorer(w)
                    nw = spawn_scorer(ctx)
                    workers[idx] = nw
                continue
            item = w["pending"]
            w["pending"] = None
            rec = {"prompt_i": item["prompt_i"], "sample": item["sample"], "task_id": item["task_id"],
                   "source": item["source"], "gt": str(item["gt"]),
                   "score": sc.get("score"), "base_score": sc.get("base_score"),
                   "length_penalty": sc.get("length_penalty"), "length_target": sc.get("length_target"),
                   "ok": bool(sc.get("score") is not None and sc["score"] > 0.5),
                   "chars": len(item.get("_out") or ""), "secs": item.get("_secs", 0),
                   "completion_tokens": (item.get("_usage") or {}).get("completion_tokens"),
                   "error": item.get("_err", "") if item.get("_out") is None else sc.get("score_error", ""),
                   "output": item.get("_out") or ""}
            if rec["score"] is None:
                n_err += 1
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); out_f.flush()
            n_done += 1
        now = time.time()
        if now - last_report >= 60:
            el = now - t_start
            rate = n_done / max(el, 1)
            print(f"[rft2] {n_done}/{total_todo} err={n_err} timeout={n_timeout} "
                  f"{rate*60:.0f}/min elapsed={el/60:.1f}m eta={(total_todo-n_done)/max(rate,1e-9)/60:.1f}m",
                  flush=True)
            last_report = now
        if not got_any:
            time.sleep(0.2)
    stop.set()
    for w in workers:
        try:
            w["in"].put(None)
        except Exception:
            pass
        kill_scorer(w)
    print(f"[rft2] finished total={n_done} err={n_err} timeout={n_timeout} "
          f"elapsed={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
