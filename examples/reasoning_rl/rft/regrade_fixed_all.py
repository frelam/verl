"""Regrade ALL code traces whose stored score is 0/-0.02 with the fixed prime_code verifier
(outputs JSON-decode fallback + stdin.buffer), and report flips. Does NOT write back yet;
dumps detail to regrade_fixed_all.json.
"""
import json, sys, collections, os
import multiprocessing as mp
R = '/opt/huawei/dataset/lhy/reasoning_RL/'
sys.path.insert(0, R + 'verl')


def _init():
    mp.current_process().daemon = False


def _fails_json(o):
    try:
        json.loads(o)
        return False
    except Exception:
        return True


def work(item):
    key, out, gt = item
    from verl.utils.reward_score.prime_code.utils import check_correctness
    if '</think>' not in out:
        return key, False
    sol = out.split('```python')[-1].split('```')[0] if '```python' in out else out
    try:
        rr, meta = check_correctness(json.loads(gt), sol, timeout=10, debug=False)
        return key, bool(rr) and all(x is True for x in rr)
    except Exception:
        return key, False


if __name__ == '__main__':
    files = ['s70_samples_n16.jsonl', 'c_le2_roundB.jsonl', 'c_le2_roundC.jsonl', 'hard_round1.jsonl']
    which = set(sys.argv[1:]) or {'all'}
    items = []
    for f in files:
        if not os.path.exists(R + 'rft/' + f):
            continue
        for l in open(R + 'rft/' + f):
            x = json.loads(l)
            if not (x.get('source') or '').startswith('code_'):
                continue
            out = x.get('output') or ''
            ok = x.get('base_score') is not None and float(x['base_score']) > 0.5 and '</think>' in out
            if ok:
                continue
            p = int(x['prompt_i'])
            # only code rows that could plausibly be affected: bad-gt prompts or .buffer usage
            try:
                g = json.loads(x['gt'])
                bad = any(_fails_json(o) for o in g.get('outputs', []))
            except Exception:
                bad = False
            if bad or '.buffer' in out:
                items.append((('tr', p, int(x['sample']), f), out, x['gt']))
    print('items', len(items), flush=True)
    ctx = mp.get_context('fork')
    res = {}
    with ctx.Pool(16, initializer=_init) as pool:
        for i, (k, ok) in enumerate(pool.imap_unordered(work, items, chunksize=4), 1):
            res[k] = ok
            if i % 200 == 0:
                print('done', i, flush=True)
    pool.terminate()
    per = collections.Counter(k[1] for k, v in res.items() if v)
    print('flips', sum(res.values()), '/', len(res), 'prompts:', len(per))
    json.dump({f'{k[0]}|{k[1]}|{k[2]}|{k[3]}': v for k, v in res.items()},
              open(R + 'rft/regrade_fixed_all.json', 'w'))
