#!/usr/bin/env python3
"""Extract the earlier hard dataset (data/opd_merge_hard: prompts the model could not solve in the
n=4 row-level probe, kept aside as the phase-2 pool) into prompt rows for this RFT pipeline.

prompt_i numbering is offset by 100000 so it never collides with the opd_merge_m_math_inf pool.
Dedupes by prompt text (the hard dir contains a few duplicate texts).
"""
import glob, hashlib, json, os
import pyarrow.parquet as pq

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'
OUT = os.path.join(ROOT, 'rft/hard_prompts.jsonl')
IDS = os.path.join(ROOT, 'rft/hard_ids.json')
OFFSET = 100000


def main():
    seen = set()
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'data/opd_merge_hard/shard/part-*.parquet'))):
        t = pq.read_table(f, columns=['prompt', 'reward_model', 'data_source', 'extra_info'])
        for r in t.to_pylist():
            pr = r['prompt'][0]['content'] if isinstance(r['prompt'], list) else r['prompt']
            h = hashlib.md5(pr.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            ei = r.get('extra_info') or {}
            pid = OFFSET + len(rows)
            rows.append({
                'prompt_i': pid, 'prompt': pr,
                'gt': (r.get('reward_model') or {}).get('ground_truth'),
                'data_source': r.get('data_source') or 'reason',
                'extra_info': ei,
                'task_id': ei.get('task_id', ''),
                'source': ei.get('orig_data_source', ''),
            })
            ids = pid
    with open(OUT, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    json.dump([r['prompt_i'] for r in rows], open(IDS, 'w'))
    print(f'hard prompts written: {len(rows)} (offset {OFFSET}) -> {OUT}; ids -> {IDS}')


if __name__ == '__main__':
    main()
