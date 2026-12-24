"""Regrade code rows of rewrite_failed_traces.jsonl with the fixed verifier (bad-outputs JSON
fallback + stdin.buffer) and update verified/score/base_score in place."""
import json, os, sys, shutil, collections
import multiprocessing as mp

R = '/opt/huawei/dataset/lhy/reasoning_RL/'


def _init():
    mp.current_process().daemon = False


def work(item):
    key, txt, gt, src = item
    sys.path.insert(0, R + 'opd_merge')
    os.environ['RFT_SCORE_LOG'] = 'off'
    import reward_mixed as M
    try:
        sc = M.compute_score(data_source='reason', solution_str=txt, ground_truth=str(gt),
                             extra_info={'orig_data_source': src})
        if isinstance(sc, dict):
            return key, float(sc['score']), float(sc.get('base_score', sc['score']))
        return key, float(sc), float(sc)
    except Exception:
        return key, None, None


if __name__ == '__main__':
    p = R + 'rft/rewrite_failed_traces.jsonl'
    rows = [json.loads(l) for l in open(p)]
    byp = {}
    for f in ('s70_samples_n16.jsonl', 'c_le2_roundB.jsonl', 'c_le2_roundC.jsonl'):
        for l in open(R + 'rft/' + f):
            x = json.loads(l)
            byp.setdefault((int(x['prompt_i']), int(x['sample'])), x)
    code_idx = [i for i, r in enumerate(rows) if (r.get('source') or '').startswith('code_') and not r['verified']]
    items = []
    for i in code_idx:
        r = rows[i]
        s = byp[(r['prompt_i'], r['src_sample'])]
        items.append(((i, r['prompt_i'], r['src_sample']), r['rewrite'], s['gt'], r.get('source')))
    print('code unverified rows to regrade', len(items), flush=True)
    ctx = mp.get_context('fork')
    res = {}
    with ctx.Pool(16, initializer=_init) as pool:
        for k, sc, b in pool.imap_unordered(work, items, chunksize=2):
            res[k] = (sc, b)
    pool.terminate()
    n_flip = 0
    for i in code_idx:
        r = rows[i]
        sc, b = res[(i, r['prompt_i'], r['src_sample'])]
        if b is not None:
            r['score'] = sc
            r['base_score'] = b
            ok = bool(float(b) > 0.5 and '</think>' in (r.get('rewrite') or ''))
            if ok and not r['verified']:
                n_flip += 1
            r['verified'] = ok
            r['regraded'] = True
    shutil.copy2(p, p + '.pre_coderegrade_bak')
    with open(p, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('flips', n_flip, 'verified total', sum(1 for r in rows if r['verified']),
          'code verified', sum(1 for r in rows if r['verified'] and (r.get('source') or '').startswith('code_')))
    vp = {r['prompt_i'] for r in rows if r['verified']}
    print('prompts with >=1 verified:', len(vp))
