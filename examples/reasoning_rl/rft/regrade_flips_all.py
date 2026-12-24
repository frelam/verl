import json, sys, collections, io
import multiprocessing as mp
R = '/opt/huawei/dataset/lhy/reasoning_RL/'
sys.path.insert(0, R + 'verl')

BADGT = {698, 723, 972, 1963, 2270, 3058, 3424, 3827, 3980, 5380, 5444, 5573}


def _init():
    mp.current_process().daemon = False
    # patch call_method: give sys.stdin a .buffer (StringIO has none) so stdinput solutions that use
    # sys.stdin.buffer (very common pattern) don't die with AttributeError.
    from verl.utils.reward_score.prime_code import testing_util as TU
    from unittest.mock import patch
    import unittest.mock as um

    def patched_call_method(method, inputs):
        if isinstance(inputs, list):
            inputs = '\n'.join(inputs)
        it = iter(inputs.split('\n'))
        buf = io.StringIO(inputs)
        buf.buffer = io.BytesIO(inputs.encode())

        @patch('builtins.open', um.mock_open(read_data=inputs))
        @patch('sys.stdin', buf)
        @patch('sys.stdin.readline', lambda *a: next(it))
        @patch('sys.stdin.readlines', lambda *a: inputs.split('\n'))
        @patch('sys.stdin.read', lambda *a: inputs)
        def inner(_m):
            try:
                return _m()
            except SystemExit:
                pass
        return inner(method)

    TU.call_method = patched_call_method


def fix_gt(gt):
    g = json.loads(gt) if isinstance(gt, str) else gt
    if not isinstance(g, dict) or 'outputs' not in g:
        return g
    out = []
    for o in g['outputs']:
        try:
            json.loads(o)
            out.append(o)
        except Exception:
            out.append(json.dumps(o))
    g2 = dict(g); g2['outputs'] = out
    return g2


def work(item):
    key, out, gt, src = item
    from verl.utils.reward_score.prime_code.utils import check_correctness
    if '</think>' not in out:
        return key, False
    sol = out.split('```python')[-1].split('```')[0] if '```python' in out else out
    try:
        rr, meta = check_correctness(fix_gt(gt), sol, timeout=10, debug=False)
        return key, bool(rr) and all(x is True for x in rr)
    except Exception:
        return key, False


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    # 1) all traces on BADGT prompts
    items = []
    files = ['s70_samples_n16.jsonl', 'c_le2_roundB.jsonl', 'c_le2_roundC.jsonl']
    hard = 'hard_round1.jsonl'
    import os
    if os.path.exists(R + 'rft/' + hard):
        files.append(hard)
    for f in files:
        for l in open(R + 'rft/' + f):
            x = json.loads(l)
            if not (x.get('source') or '').startswith('code_'):
                continue
            p = int(x['prompt_i'])
            out = x.get('output') or ''
            ok = x.get('base_score') is not None and float(x['base_score']) > 0.5 and '</think>' in out
            if ok:
                continue
            if p in BADGT or '.buffer' in out:
                items.append((('tr', p, int(x['sample']), f[:5]), out, x['gt'], x.get('source')))
    print('traces to regrade', len(items), flush=True)
    ctx = mp.get_context('fork')
    res = {}
    with ctx.Pool(16, initializer=_init) as pool:
        for i, (k, ok) in enumerate(pool.imap_unordered(work, items, chunksize=4), 1):
            res[k] = ok
            if i % 200 == 0:
                print('done', i, flush=True)
    pool.terminate()
    tr = collections.defaultdict(int)
    for k, ok in res.items():
        if ok:
            tr[k[1]] += 1
    print('total flips ok', sum(res.values()), '/', len(res))
    print('prompts with >=1 newly ok trace:', len(tr))
    bysrc = collections.Counter()
    for k, ok in res.items():
        if ok:
            bysrc[k[3]] += 1
    print('by file', bysrc)
    json.dump({'flips_ok': sum(res.values()), 'prompts': {str(p): c for p, c in tr.items()},
               'detail': {f'{k[0]}|{k[1]}|{k[2]}|{k[3]}': v for k, v in res.items()}},
              open(R + 'rft/regrade_flips_all.json', 'w'))
    for p, c in sorted(tr.items()):
        print('  prompt', p, 'newly ok traces', c)
