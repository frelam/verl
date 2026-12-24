#!/usr/bin/env python3
"""Strong-model reasoning FILTER for the traces that build_sft_data2 will select.

Runs AFTER the sampling rounds: selects the exact same trajectories build_sft_data2 would keep
(A=2 inverse-rate rule for normal prompts, min(c, 6) for the c<=2 rounds, rewrites = verified
only), then asks deepseek-flash for each one: `VERDICT: PASS` or `VERDICT: REJECT <reason>`
(obvious reasoning error). Never rewrites. Writes one jsonl row per judged trace so
build_sft_data2 --filter-log can drop the REJECT ones.

Resumable: re-reads --out and skips already-judged (prompt_i, sample, source-key) pairs.
"""
import argparse, collections, concurrent.futures, json, math, os, sys, time

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'
sys.path.insert(0, os.path.join(ROOT, 'rft'))
OS_ENV = {'RFT_SCORE_LOG': 'off'}


def keep_count(c, n, A, k_max):
    if c <= 0 or n <= 0:
        return 0
    p = c / float(n)
    k = math.ceil(A / p)
    return max(1, min(int(k), k_max, c))


def load_selected(samples, extra_samples, extra_ids_file, extra_cap, A, k_max):
    import glob
    import pyarrow.parquet as pq
    prompts = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'data/opd_merge_m_math_inf/shard/part-*.parquet'))):
        t = pq.read_table(f, columns=['prompt'])
        for row in t.to_pylist():
            prompts[len(prompts)] = row['prompt'][0]['content'] if isinstance(row['prompt'], list) else row['prompt']
    hp = os.path.join(ROOT, 'rft/hard_prompts.jsonl')
    if os.path.exists(hp):
        for l in open(hp):
            l = l.strip()
            if l:
                try:
                    r = json.loads(l)
                    prompts[int(r['prompt_i'])] = r['prompt']
                except Exception:
                    pass
    by_prompt = collections.defaultdict(dict)
    for path in list(samples) + list(extra_samples):
        if not os.path.exists(path):
            continue
        for l in open(path):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if 'src_sample' in r:  # rewrite rows: only verified ones (sample slot = src+1000)
                if not r.get('verified'):
                    continue
                r = {'prompt_i': r['prompt_i'], 'sample': int(r['src_sample']) + 1000,
                     'task_id': r.get('task_id', ''), 'source': r.get('source', ''),
                     'output': r.get('rewrite') or '', 'score': r.get('score'),
                     'base_score': r.get('base_score')}
            by_prompt[int(r['prompt_i'])][int(r.get('sample', -1))] = r
    extra_ids = set(int(x) for x in json.load(open(extra_ids_file))) if extra_ids_file else set()
    picked = []
    for pid, mp_ in by_prompt.items():
        rows = [r for r in mp_.values() if r.get('score') is not None]
        correct = [r for r in rows if (r.get('base_score') is not None and float(r['base_score']) > 0.5
                                       and r.get('output') and '</think>' in r['output'])]
        c = len(correct)
        if c == 0:
            continue
        k = min(c, extra_cap) if pid in extra_ids else keep_count(c, len(rows), A, k_max)
        correct.sort(key=lambda r: (-float(r['score']), len(r['output'])))
        seen, cnt = set(), 0
        for r in correct:
            sig = r['output'][:200]
            if sig in seen:
                continue
            seen.add(sig)
            picked.append((pid, int(r.get('sample', -1)), prompts.get(pid), r))
            cnt += 1
            if cnt >= k:
                break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', nargs='+', default=[os.path.join(ROOT, 'rft/s70_samples_n16.jsonl')])
    ap.add_argument('--extra-samples', nargs='+',
                    default=[os.path.join(ROOT, 'rft/c_le2_roundB.jsonl'),
                             os.path.join(ROOT, 'rft/c_le2_roundC.jsonl'),
                             os.path.join(ROOT, 'rft/rewrite_failed_traces.jsonl')])
    ap.add_argument('--extra-ids', default=os.path.join(ROOT, 'rft/c_le2_incl0_ids.json'))
    ap.add_argument('--extra-cap', type=int, default=6)
    ap.add_argument('--A', type=float, default=2.0)
    ap.add_argument('--k-max', type=int, default=16)
    ap.add_argument('--out', default=os.path.join(ROOT, 'rft/filter_reasoning_all.jsonl'))
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--max-tokens', type=int, default=8000)
    ap.add_argument('--limit', type=int, default=0, help='debug: only judge the first N todo items')
    args = ap.parse_args()

    budget = {'RFT_SCORE_LOG': 'off'}
    os.environ.update(budget)
    sys.path.insert(0, os.path.join(ROOT, 'rft'))
    import filter_reasoning as F  # build_prompt / audit_one / chat

    picked = load_selected(args.samples, args.extra_samples, args.extra_ids, args.extra_cap, args.A, args.k_max)
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                d = json.loads(l)
                # Only a real verdict counts as done; an ERR row (e.g. HTTP 401 from a dead API key)
                # must be retried on the next run instead of silently skipping that trace.
                if d.get('verdict') in ('PASS', 'REJECT'):
                    done.add((int(d['prompt_i']), int(d['sample'])))
            except Exception:
                continue
    todo = [(pid, sid, pr, r) for pid, sid, pr, r in picked if (pid, sid) not in done and pr]
    if args.limit:
        todo = todo[:args.limit]
    print(f'[filter_selected] selected={len(picked)} already_done={len(done)} todo={len(todo)}', flush=True)
    if not todo:
        return

    def work(item):
        pid, sid, pr, r = item
        it = (pid, sid, pr, str(r.get('gt')), r.get('source') or '', r['output'])
        return F.audit_one(it, args.retries, args.max_tokens)

    t0 = time.time()
    stats = collections.Counter()
    with open(args.out, 'a') as fh, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            rec = f.result()
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
            stats[rec.get('verdict') or 'ERR'] += 1
            if (i + 1) % 200 == 0:
                print(f"[filter_selected] {i+1}/{len(todo)} {dict(stats)} ({time.time()-t0:.0f}s)", flush=True)
    print(f'[filter_selected] done {dict(stats)} in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
