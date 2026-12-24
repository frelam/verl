import json, os, sys, argparse, time
from concurrent.futures import ProcessPoolExecutor

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL/rft/'


def rescore_one(r):
    sys.path.insert(0, '/opt/huawei/dataset/lhy/reasoning_RL/opd_merge')
    os.environ['RFT_SCORE_LOG'] = 'off'
    import reward_mixed as R
    try:
        sc = R.compute_score(data_source='reason', solution_str=r['output'], ground_truth=str(r['gt']),
                             extra_info={'orig_data_source': r.get('source') or ''})
        new = float(sc['score']) if isinstance(sc, dict) else float(sc)
    except Exception:
        new = None
    return new


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('file')
    args = ap.parse_args()
    p = args.file if os.path.isabs(args.file) else ROOT + args.file
    rows = [json.loads(l) for l in open(p) if l.strip()]
    todo = [r for r in rows if (r.get('source') or '').startswith('code_')
            and r.get('score') is not None and float(r['score']) <= 0.5 and r.get('output')]
    print(f'{p}: rows={len(rows)} code_wrong={len(todo)}', flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=16) as ex:
            news = list(ex.map(rescore_one, todo, chunksize=8))
        ok = {(t['prompt_i'], t['sample']): n for t, n in zip(todo, news) if n is not None and n > 0.5}
        print(f'  flips={len(ok)}', flush=True)
        if ok:
            bak = p + '.pre_rescore_bak'
            if not os.path.exists(bak):
                os.system(f'cp -a {p} {bak}')
            tmp = p + '.tmp'
            with open(tmp, 'w') as fh:
                for r in rows:
                    k = (r['prompt_i'], r['sample'])
                    if k in ok and r.get('score') is not None and float(r['score']) <= 0.5:
                        r['score'] = ok[k]
                        r['base_score'] = 1.0 if ok[k] > 0.5 else ok[k]
                        r['rescored_code'] = True
                    fh.write(json.dumps(r, ensure_ascii=False) + '\n')
            os.replace(tmp, p)
            print('  applied', flush=True)
