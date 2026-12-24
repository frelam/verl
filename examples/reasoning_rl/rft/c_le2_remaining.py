import json, os, sys, argparse, collections, glob

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'

def load_correct_by_prompt(files):
    """prompt_i -> number of correct traces and list of correct sample ids"""
    res = collections.defaultdict(list)
    for f in files:
        if not os.path.exists(f):
            continue
        for l in open(f):
            if not l.strip():
                continue
            r = json.loads(l)
            ok = (r.get('base_score') is not None and float(r['base_score']) > 0.5
                  and '</think>' in (r.get('output') or ''))
            if ok:
                res[int(r['prompt_i'])].append(int(r['sample']))
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['B', 'C'], required=True)
    args = ap.parse_args()
    main_file = ROOT + '/rft/s70_samples_n16.jsonl'
    b_file = ROOT + '/rft/c_le2_roundB.jsonl'
    c_file = ROOT + '/rft/c_le2_roundC.jsonl'
    files = [main_file, b_file] + ([c_file] if args.stage == 'C' else [])
    corr = load_correct_by_prompt(files)
    ids = json.load(open(ROOT + '/rft/c_le2_incl0_ids.json'))
    remaining = [p for p in ids if not corr.get(p)]
    json.dump(remaining, open(ROOT + '/rft/c_le2_remaining_ids.json', 'w'))
    # stats
    num_with = sum(1 for p in ids if corr.get(p))
    tot = sum(len(corr.get(p, [])) for p in ids)
    print(f'[c_le2] stage={args.stage} prompts={len(ids)} with_correct={num_with} total_correct={tot} '
          f'remaining_no_correct={len(remaining)}')
    if args.stage == 'C':
        json.dump(remaining, open(ROOT + '/rft/c_le2_no_success.json', 'w'))
        print(f'[c_le2] no-success prompts written -> {ROOT}/rft/c_le2_no_success.json ({len(remaining)})')
