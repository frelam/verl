"""Re-verify rewrite_failed_traces.jsonl with non-daemonic pool workers.

Why: mp.Pool workers are daemonic -> inside them verl.utils.reward_score.math_verify spawns its own
pool -> 'daemonic processes are not allowed to have children' -> math_verify returns 0.0 and the
score silently falls back to math_dapo. Setting daemon=False in the pool initializer restores it.
Writes a new file with a `score_nd` / `base_score_nd` added so we can see what changed.
"""
import collections, json, os, sys, time
import multiprocessing as mp

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'


def init():
    mp.current_process().daemon = False


def verify_one(pair):
    key, txt, gt, source = pair
    sys.path.insert(0, os.path.join(ROOT, 'opd_merge'))
    os.environ['RFT_SCORE_LOG'] = 'off'
    import reward_mixed as R
    try:
        sc = R.compute_score(data_source='reason', solution_str=txt, ground_truth=str(gt),
                             extra_info={'orig_data_source': source})
        if isinstance(sc, dict):
            return key, float(sc['score']), float(sc.get('base_score', sc['score']))
        return key, float(sc), float(sc)
    except Exception as e:  # noqa: BLE001
        return key, None, str(e)[:120]


if __name__ == '__main__':
    rows = [json.loads(l) for l in open(ROOT + '/rft/rewrite_failed_traces.jsonl') if l.strip()]
    byp = {}
    for f in ('c_le2_roundB.jsonl', 'c_le2_roundC.jsonl', 's70_samples_n16.jsonl'):
        for l in open(ROOT + '/rft/' + f):
            r = json.loads(l)
            byp[(int(r['prompt_i']), int(r['sample']))] = r
    items = []
    for r in rows:
        rr = byp.get((r['prompt_i'], r['src_sample']))
        txt = r.get('rewrite') or ''
        if rr is not None and txt and '</think>' in txt:
            items.append(((r['prompt_i'], r['src_sample']), txt, str(rr.get('gt')), r.get('source') or ''))
    print('reverify', len(items), flush=True)
    t0 = time.time()
    ctx = mp.get_context('fork')
    out = {}
    pool = ctx.Pool(16, initializer=init)
    try:
        for i, (k, s, b) in enumerate(pool.imap_unordered(verify_one, items), 1):
            out[k] = (s, b)
            if i % 200 == 0:
                print('done', i, round(time.time() - t0, 1), flush=True)
    finally:
        pool.terminate()
        pool.join()
    flips = 0
    new_rows = []
    for r in rows:
        k = (r['prompt_i'], r['src_sample'])
        s, b = out.get(k, (None, None))
        if isinstance(b, str):
            s, b = None, None
        if b is not None and float(b) > 0.5 and r.get('base_score') is not None and float(r['base_score']) <= 0.5:
            flips += 1
        nr = dict(r)
        nr['score_nd'] = s
        nr['base_score_nd'] = b
        new_rows.append(nr)
    json.dump({'flips_low_to_high': flips}, open(ROOT + '/rft/reverify_stat.json', 'w'))
    with open(ROOT + '/rft/rewrite_failed_traces.nd.jsonl', 'w') as fh:
        for nr in new_rows:
            fh.write(json.dumps(nr, ensure_ascii=False) + '\n')
    print('flips low->high', flips, 'took', round(time.time() - t0, 1), flush=True)
