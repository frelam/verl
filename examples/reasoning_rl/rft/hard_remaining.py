import json, os, sys, argparse, collections

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'


def load_correct(files):
    res = collections.defaultdict(list)
    for f in files:
        if not os.path.exists(f):
            continue
        for l in open(f):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            ok = (r.get('base_score') is not None and float(r['base_score']) > 0.5
                  and '</think>' in (r.get('output') or ''))
            if ok:
                res[int(r['prompt_i'])].append(int(r['sample']))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['1', '2'], required=True)
    ap.add_argument('--ids', default=ROOT + '/rft/hard_ids_novel.json')
    ap.add_argument('--out-remaining', default=ROOT + '/rft/hard_remaining_ids.json')
    ap.add_argument('--out-nosuccess', default=ROOT + '/rft/hard_no_success.json')
    args = ap.parse_args()
    files = [ROOT + '/rft/hard_round1.jsonl'] + ([ROOT + '/rft/hard_round2.jsonl'] if args.stage == '2' else [])
    corr = load_correct(files)
    ids = json.load(open(args.ids))
    remaining = [p for p in ids if not corr.get(p)]
    json.dump(remaining, open(args.out_remaining, 'w'))
    withc = sum(1 for p in ids if corr.get(p))
    tot = sum(len(corr.get(p, [])) for p in ids)
    print(f'[hard] stage={args.stage} prompts={len(ids)} with_correct={withc} total_correct={tot} '
          f'remaining={len(remaining)}')
    if args.stage == '2':
        json.dump(remaining, open(args.out_nosuccess, 'w'))
        print(f'[hard] no-success prompts written -> {args.out_nosuccess} ({len(remaining)})')
