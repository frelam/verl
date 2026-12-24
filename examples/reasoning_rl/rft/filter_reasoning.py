#!/usr/bin/env python3
"""FILTER ONLY (no rewriting, no distillation): judge already-CORRECT RFT traces with a strong
model (yibuapi deepseek-flash) and reject traces whose REASONING is obviously wrong.

For each correct trace (base_score>0.5 and '</think>' present):
  ask deepseek-flash: does the reasoning have an OBVIOUS logical error?
    - step that does not follow / false claim the argument depends on / unjustified jump /
      contradiction with the ground truth / garbled self-contradictory CoT  -> VERDICT: REJECT
    - genuine reflection / backtracking / self-verification / verbosity / abandoned wrong
      side path  -> VERDICT: PASS
  The trace text is NEVER modified. PASS -> kept as-is. REJECT -> dropped from SFT data.

Output jsonl per trace:
  prompt_i, sample, source, verdict (PASS|REJECT), reason, error, original_len
"""
import argparse, collections, concurrent.futures, json, os, random, re, sys, time, urllib.request

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'
# Default: local vLLM judge (Qwen3.5-35B-A3B, judge35b on :8301).  The remote APIs (minimax
# quota exhausted; yibuapi key 401) are no longer used.  Override with RFT_LLM_BASE /
# RFT_LLM_KEY_FILE / RFT_LLM_MODEL if needed.
API_URL = os.environ.get('RFT_LLM_BASE') or 'http://127.0.0.1:8301/v1/chat/completions'
MODEL = os.environ.get('RFT_LLM_MODEL') or 'judge35b'
KEY_FILE = os.environ.get('RFT_LLM_KEY_FILE') or os.path.join(ROOT, 'rft/.minimax_key')


def load_key():
    if '127.0.0.1' in API_URL or 'localhost' in API_URL:
        return 'EMPTY'
    k = os.environ.get('RFT_LLM_KEY') or os.environ.get('MINIMAX_CN_API_KEY')
    if k:
        return k.strip()
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE).read().strip()
    raise RuntimeError('LLM key not found')


def chat(messages, max_tokens=8000, timeout=1200):
    payload = {'model': MODEL, 'max_tokens': max_tokens, 'messages': messages}
    if os.environ.get('RFT_LLM_NO_THINK', '1' if ('127.0.0.1' in API_URL or 'localhost' in API_URL) else '0') == '1':
        payload['chat_template_kwargs'] = {'enable_thinking': False}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(API_URL, data=body,
                                 headers={'content-type': 'application/json',
                                          'Authorization': 'Bearer ' + load_key()})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    if data.get('error'):
        raise RuntimeError(f"api error: {str(data['error'])[:200]}")
    msg = (data.get('choices') or [{}])[0].get('message', {}) or {}
    content = msg.get('content') or ''
    if isinstance(content, list):
        content = ''.join(b.get('text', '') for b in content if isinstance(b, dict))
    return content if isinstance(content, str) else str(content)


def build_prompt(problem, gt, source, trace):
    gt_txt = str(gt)
    if len(gt_txt) > 8000:
        gt_txt = gt_txt[:8000] + ' ...(truncated)'
    if source.startswith('code_'):
        kind = ('This is a competitive-programming task; the trace contains a Python solution and the '
                'test cases (json inputs/outputs) are the ground truth.\n')
    else:
        kind = 'The reference answer / grading constraints are the ground truth.\n'
    return (
        'You are a strict reviewer of solution traces for training data. You are given a '
        'problem, the ground truth, and a solution trace that ALREADY REACHED THE CORRECT FINAL '
        'ANSWER. Your ONLY job: decide whether the reasoning contains an OBVIOUS logical error.\n' + kind +
        '\n# Problem\n' + problem +
        '\n\n## Ground truth\n' + gt_txt +
        '\n\n## Trace to judge\n<trace>\n' + trace[:60000] + '\n</trace>\n\n'
        'What counts as an OBVIOUS ERROR (reject):\n'
        '- a step that does not follow from the previous one, a false claim / wrong formula that '
        'the argument depends on, an unjustified jump, or using a wrong intermediate "fact";\n'
        '- contradiction with the ground truth in the reasoning (even if the final answer is right);\n'
        '- a garbled / self-contradictory chain of thought.\n'
        'What does NOT count as an error (accept):\n'
        '- genuine reflection, backtracking, self-verification, or checking an alternative path '
        'before returning to the right answer (this is valuable, not an error);\n'
        '- verbosity, repetition, or over-explaining of a correct argument;\n'
        '- a final answer stated in a different but equivalent form;\n'
        '- a wrong side path that is later explicitly abandoned and corrected.\n\n'
        'Output format (strict, no extra text):\n'
        '`VERDICT: PASS` if there is no obvious reasoning error.\n'
        '`VERDICT: REJECT` followed by a one-line reason if there is an obvious reasoning error.'
    )


_VERDICT_RE = re.compile(r'VERDICT\s*:\s*(PASS|REJECT)\b')


def parse_verdict(txt):
    s = (txt or '').strip()
    # local judge (vLLM without a reasoning parser) returns the raw <think>...</think> block in
    # content; only the text AFTER the closing tag carries the actual verdict.
    if '</think>' in s:
        s = s.rsplit('</think>', 1)[-1].strip()
    elif s.startswith('<think>'):
        s = ''
    # take the LAST verdict mention: the local model sometimes quotes "VERDICT: PASS/REJECT" of the
    # instruction while reasoning and then gives its real verdict at the end.
    ms = list(_VERDICT_RE.finditer(s))
    if ms:
        m = ms[-1]
        if m.group(1).upper() == 'PASS':
            return 'PASS', ''
        rest = s[m.end():].strip()
        reason = rest.split('\n', 1)[0].strip()[:500]
        return 'REJECT', reason or s[max(0, m.start() - 80):m.end() + 120]
    up = s.upper()
    if up.startswith('VERDICT: REJECT') or up.startswith('VERDICT:REJECT'):
        reason = s.split('\n', 1)[1].strip()[:500] if '\n' in s else ''
        return 'REJECT', reason or s[:300]
    if up.startswith('VERDICT: PASS') or up.startswith('VERDICT:PASS'):
        return 'PASS', ''
    return 'PASS', 'unparsed:' + s[:200]


def audit_one(item, retries=2, max_tokens=8000):
    pid, sid, problem, gt, source, trace = item
    prompt = build_prompt(problem, gt, source, trace)
    msgs = [{'role': 'user', 'content': prompt}]
    out = {'prompt_i': pid, 'sample': sid, 'source': source, 'verdict': None,
           'reason': '', 'error': '', 'original_len': len(trace)}
    for attempt in range(retries + 1):
        try:
            txt = chat(msgs, max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001
            out['error'] = f'{type(e).__name__}: {str(e)[:200]}'
            time.sleep(5 * (attempt + 1))
            continue
        v, r = parse_verdict(txt)
        out['verdict'], out['reason'], out['error'] = v, r, ''
        return out
    out['verdict'] = None
    return out


def load_prompt_texts():
    import glob
    import pyarrow.parquet as pq
    import sys as _sys
    _sys.path.insert(0, os.path.join(ROOT, 'rft'))
    from prompt_pool import load_prompt_texts as _load
    return _load()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', nargs='+', default=[os.path.join(ROOT, 'rft/s70_samples_n16.jsonl')])
    ap.add_argument('--out', default=os.path.join(ROOT, 'rft/filter_reasoning.jsonl'))
    ap.add_argument('--limit', type=int, default=20)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--max-tokens', type=int, default=8000)
    ap.add_argument('--sources', default='', help='comma-separated source filter')
    ap.add_argument('--seed', type=int, default=20261222)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    src_filter = set(x for x in args.sources.split(',') if x)
    rows = []
    for f in args.samples:
        for l in open(f):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if (r.get('base_score') is not None and float(r['base_score']) > 0.5
                    and r.get('output') and '</think>' in r['output']):
                if src_filter and (r.get('source') or '') not in src_filter:
                    continue
                rows.append(r)
    rng.shuffle(rows)
    rows = rows[:args.limit]

    prompts = load_prompt_texts()
    items = []
    for r in rows:
        p = int(r['prompt_i'])
        pr = prompts.get(p)
        if pr is None:
            continue
        items.append((p, int(r['sample']), pr, str(r.get('gt')), r.get('source') or '', r['output']))
    print(f'[filter] traces to judge={len(items)}', flush=True)

    out_fh = open(args.out, 'w')
    t0 = time.time()
    stats = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(audit_one, it, args.retries, args.max_tokens) for it in items]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            rec = f.result()
            out_fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out_fh.flush()
            stats[(rec['verdict'] or 'ERR')] += 1
            print(f"[filter] {i+1}/{len(items)} verdict={rec['verdict']} src={rec['source']} "
                  f"len={rec['original_len']} reason={str(rec['reason'])[:140]} err={rec['error'][:80]}",
                  flush=True)
    out_fh.close()
    print(f'[filter] done in {time.time()-t0:.0f}s: {dict(stats)}', flush=True)


if __name__ == '__main__':
    main()
