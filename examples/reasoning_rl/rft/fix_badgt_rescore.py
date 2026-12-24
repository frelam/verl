"""Regrade stored code traces on prompts whose GT `outputs` are not JSON-encoded (the verifier used
to crash -> everything scored -0.02). Uses the fixed prime_code verifier and writes improved scores
back into the jsonl (backup .pre_badgt_bak).

Usage: fix_badgt_rescore.py <file.jsonl> [more files...]
"""
import json, os, sys, shutil, collections
import multiprocessing as mp

R = '/opt/huawei/dataset/lhy/reasoning_RL/'
sys.path.insert(0, R + 'verl')


def _init():
    mp.current_process().daemon = False


def _bad_outputs(gt):
    try:
        g = json.loads(gt) if isinstance(gt, str) else gt
    except Exception:
        return False
    if not isinstance(g, dict) or g.get('fn_name') is None:
        return False
    for o in g.get('outputs') or []:
        try:
            json.loads(o)
        except Exception:
            return True
    return False


def work(item):
    key, out, gt = item
    from verl.utils.reward_score.prime_code.utils import check_correctness
    if '</think>' not in out:
        return key, None
    sol = out.split('```python')[-1].split('```')[0] if '```python' in out else out
    try:
        rr, meta = check_correctness(json.loads(gt), sol, timeout=10, debug=False)
        ok = bool(rr) and all(x is True for x in rr)
    except Exception:
        ok = False
    return key, ok


if __name__ == '__main__':
    files = sys.argv[1:]
    for f in files:
        p = f if os.path.isabs(f) else R + 'rft/' + f
        rows = [json.loads(l) for l in open(p) if l.strip()]
        bad_p = set()
        for r in rows:
            if (r.get('source') or '').startswith('code_') and _bad_outputs(r.get('gt')):
                bad_p.add(int(r['prompt_i']))
        idx = []
        for i, r in enumerate(rows):
            if int(r['prompt_i']) in bad_p and (r.get('source') or '').startswith('code_'):
                ok = r.get('base_score') is not None and float(r['base_score']) > 0.5 and '</think>' in (r.get('output') or '')
                if not ok:
                    idx.append(i)
        print(f'{os.path.basename(p)}: bad_gt_prompts={len(bad_p)} rows_to_regrade={len(idx)}', flush=True)
        if not idx:
            continue
        items = []
        for i in idx:
            r = rows[i]
            items.append((('tr', r['prompt_i'], int(r['sample'])), r.get('output') or '', r['gt']))
        ctx = mp.get_context('fork')
        res = {}
        with ctx.Pool(16, initializer=_init) as pool:
            for k, ok in pool.imap_unordered(work, items, chunksize=4):
                res[k] = ok
        pool.terminate()
        n_flip = 0
        for i in idx:
            r = rows[i]
            ok = res.get(('tr', r['prompt_i'], int(r['sample'])))
            if ok:
                r['score'] = 1.0
                r['base_score'] = 1.0
                r['rescored_badgt'] = True
                n_flip += 1
        bak = p + '.pre_badgt_bak'
        if not os.path.exists(bak):
            shutil.copy2(p, bak)
        tmp = p + '.tmp_badgt'
        with open(tmp, 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
        os.replace(tmp, p)
        print(f'  flipped {n_flip} rows', flush=True)
