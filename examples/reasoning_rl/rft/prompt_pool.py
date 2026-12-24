"""Prompt-text lookup shared by the RFT scripts: opd_merge_m_math_inf shards + hard_prompts.jsonl."""
import glob, json, os
import pyarrow.parquet as pq

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'
HARD_PROMPTS = os.path.join(ROOT, 'rft/hard_prompts.jsonl')


def load_prompt_texts(extra_jsonl=None):
    prompts = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'data/opd_merge_m_math_inf/shard/part-*.parquet'))):
        t = pq.read_table(f, columns=['prompt'])
        for row in t.to_pylist():
            prompts[len(prompts)] = row['prompt'][0]['content'] if isinstance(row['prompt'], list) else row['prompt']
    for path in ([HARD_PROMPTS] + ([extra_jsonl] if extra_jsonl else [])):
        if not path or not os.path.exists(path):
            continue
        with open(path) as fh:
            for l in fh:
                l = l.strip()
                if not l:
                    continue
                try:
                    r = json.loads(l)
                    prompts[int(r['prompt_i'])] = r['prompt']
                except Exception:
                    continue
    return prompts
