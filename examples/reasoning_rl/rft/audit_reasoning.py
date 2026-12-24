#!/usr/bin/env python3
"""Audit / repair the reasoning of ALREADY-CORRECT RFT traces with a strong model (yibuapi deepseek-flash).

For each correct trace (base_score>0.5 and '</think>' present):
  1. ask the strong model to audit the reasoning quality:
       - is the reasoning sound and does it really reach the answer?
       - is there over-redundancy: circling on one small point, or continuing to explore
         wrong paths after the correct answer was already found?
       - KEEP genuine reflection / verification steps (do not strip them).
     Answer is either `VERDICT: PASS` or `VERDICT: FIX` + a complete corrected trace
     (starting with <think>, ending </think> + final answer in \boxed{} or ```python```).
  2. if FIX: verify the rewritten trace with the local reward (reward_mixed.compute_score).
     If it fails local verification (base_score<=0.5 or no </think>), retry the strong model
     with the failure feedback, up to --retries times.
  3. PASS traces are kept unchanged; fixed traces are kept only if verified.

Output jsonl per trace:
  prompt_i, sample, source, verdict, action (keep|fix|fix_failed|error),
  original_len, fixed (text or None), score/base_score of fixed, retries
"""
import argparse, collections, concurrent.futures, json, os, sys, time, urllib.request

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'

API_URL = 'https://yibuapi.com/v1/chat/completions'
MODEL = 'deepseek-flash'
KEY_FILE = os.path.join(ROOT, 'rft/.yibu_key')


def load_key():
    k = os.environ.get('YIBU_API_KEY')
    if k:
        return k.strip()
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE).read().strip()
    raise RuntimeError('YIBU_API_KEY not found')


def chat(messages, max_tokens=24000, timeout=1800):
    body = json.dumps({'model': MODEL, 'max_tokens': max_tokens, 'messages': messages}).encode()
    req = urllib.request.Request(API_URL, data=body,
                                 headers={'content-type': 'application/json',
                                          'Authorization': 'Bearer ' + load_key()})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    if data.get('error'):
        raise RuntimeError(f"api error: {str(data['error'])[:200]}")
    msg = (data.get('choices') or [{}])[0].get('message', {}) or {}
    reasoning = msg.get('reasoning_content') or ''
    content = msg.get('content') or ''
    if not reasoning and isinstance(content, list):
        content = ''.join(b.get('text', '') for b in content if isinstance(b, dict))
    content = content if isinstance(content, str) else str(content)
    if '</think>' not in content:
        if reasoning:
            return '<think>\n' + reasoning + '\n</think>\n' + content
        return '<think>\n' + content + '\n</think>\n'
    return content


def build_prompt(problem, gt, source, trace, feedback=''):
    gt_txt = str(gt)
    if len(gt_txt) > 8000:
        gt_txt = gt_txt[:8000] + ' ...(truncated)'
    if source.startswith('code_'):
        kind = ('This is a competitive-programming task. The trace contains a Python solution. '
                'The test cases (json with inputs/outputs) are given as ground truth so you can '
                'check edge cases.\n')
    else:
        kind = 'The reference answer / grading constraints are given as ground truth.\n'
    fb = ('\n\nIMPORTANT: a previous rewrite failed the automated checker. Reason: ' + feedback
          + '\nFix that and output the full corrected trace again.') if feedback else ''
    return (
        'You are a strict reasoning auditor for training data. You are given a problem, the '
        'ground truth, and a solution trace that ALREADY REACHES THE CORRECT ANSWER. Your job is '
        'to check whether its reasoning is clean, and repair it if needed.\n' + kind +
        '\n# Problem\n' + problem +
        '\n\n## Ground truth\n' + gt_txt +
        '\n\n## Trace to audit\n<trace>\n' + trace[:60000] + '\n</trace>\n\n'
        'Audit rules:\n'
        '1. Is the reasoning logically sound and does it genuinely lead to the correct final answer?\n'
        '2. Is there OVER-REDUNDANCY that should be removed? Two allowed types:\n'
        '   (a) circling on one small point (repeating the same doubt / re-deriving the same tiny step);\n'
        '   (b) continuing to explore other (wrong) paths / second-guessing / re-verifying endlessly '
        'AFTER the correct answer was already found.\n'
        '3. DO NOT remove genuine reflection or self-verification steps — they are valuable and must '
        'be kept. Do not shorten a solution that is already concise.\n'
        '4. Do NOT change the final answer unless the reasoning is wrong; if the reasoning is wrong, '
        'fix the reasoning and make sure the final answer is correct.\n\n'
        'Output format (strict):\n'
        '- If the trace is already fine: output exactly `VERDICT: PASS` and nothing else.\n'
        '- If it needs repair: output `VERDICT: FIX` on the first line, then the COMPLETE corrected '
        'trace: starting with <think>, ending the reasoning with </think>, then the final answer '
        'in \\boxed{...} (or, for code tasks, a single ```python ... ``` block).\n'
        'Do not add any other commentary.' + fb
    )


def parse_verdict(txt):
    s = (txt or '').strip()
    if s.startswith('VERDICT: PASS') or s.startswith('VERDICT:PASS'):
        return 'PASS', None
    if s.startswith('VERDICT: FIX') or s.startswith('VERDICT:FIX'):
        body = s.split('\n', 1)[1] if '\n' in s else ''
        return 'FIX', body.strip()
    # tolerate a missing header: treat a text containing a think block as a fix
    if '<think>' in s and '</think>' in s:
        return 'FIX', s
    return 'PASS', None


def audit_one(item, retries=2, max_tokens=16000):
    pid, sid, problem, gt, source, trace = item
    prompt = build_prompt(problem, gt, source, trace)
    msgs = [{'role': 'user', 'content': prompt}]
    out = {'prompt_i': pid, 'sample': sid, 'source': source, 'verdict': None, 'action': 'error',
           'original_len': len(trace), 'fixed': None, 'score': None, 'base_score': None,
           'retries': 0, 'error': ''}
    for attempt in range(retries + 1):
        try:
            txt = chat(msgs, max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001
            out['error'] = f'{type(e).__name__}: {str(e)[:200]}'
            time.sleep(5 * (attempt + 1))
            continue
        verdict, body = parse_verdict(txt)
        out['verdict'] = verdict
        if verdict == 'PASS':
            out['action'] = 'keep'
            out['error'] = ''
            return out
        # FIX: verify locally
        sc, base = verify_texts([(body, str(gt), source)])[0]
        out['retries'] = attempt
        out['score'], out['base_score'] = sc, base
        out['fixed'] = body
        if base is not None and base > 0.5 and '</think>' in body:
            out['action'] = 'fix'
            out['error'] = ''
            return out
        fb = f'local verification failed (score={sc}, base_score={base}, </think>={"</think>" in body})'
        msgs.append({'role': 'assistant', 'content': txt})
        msgs.append({'role': 'user', 'content': 'Your rewrite failed the automated checker: ' + fb + '. Output VERDICT: FIX again with the full corrected trace.'})
        out['error'] = fb
    out['action'] = 'fix_failed' if out['fixed'] else 'error'
    return out


def _verify_batch(pairs):
    sys.path.insert(0, os.path.join(ROOT, 'opd_merge'))
    os.environ['RFT_SCORE_LOG'] = 'off'
    import reward_mixed as R
    res = []
    for txt, gt, source in pairs:
        try:
            sc = R.compute_score(data_source='reason', solution_str=txt, ground_truth=gt,
                                 extra_info={'orig_data_source': source})
            if isinstance(sc, dict):
                res.append((float(sc['score']), float(sc.get('base_score', sc['score']))))
            else:
                res.append((float(sc), float(sc)))
        except Exception:
            res.append((None, None))
    return res


def verify_texts(pairs):
    """Run one local reward check in a fresh fork pool (prime_code needs fork)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        return list(ex.map(_verify_batch, [pairs]))[0]


def load_prompt_texts():
    import glob
    import pyarrow.parquet as pq
    prompts = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'data/opd_merge_m_math_inf/shard/part-*.parquet'))):
        t = pq.read_table(f, columns=['prompt'])
        for row in t.to_pylist():
            prompts[len(prompts)] = row['prompt'][0]['content'] if isinstance(row['prompt'], list) else row['prompt']
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', nargs='+', default=[os.path.join(ROOT, 'rft/s70_samples_n16.jsonl')])
    ap.add_argument('--out', default=os.path.join(ROOT, 'rft/audit_reasoning.jsonl'))
    ap.add_argument('--limit', type=int, default=20, help='how many correct traces to audit')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--max-tokens', type=int, default=16000)
    ap.add_argument('--sources', default='', help='comma-separated source filter')
    ap.add_argument('--seed', type=int, default=20261222)
    args = ap.parse_args()

    import random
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
    print(f'[audit] traces to audit={len(items)}', flush=True)

    out_fh = open(args.out, 'w')
    t0 = time.time()
    stats = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(audit_one, it, args.retries, args.max_tokens) for it in items]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            rec = f.result()
            out_fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out_fh.flush()
            stats[rec['action']] += 1
            print(f"[audit] {i+1}/{len(items)} action={rec['action']} verdict={rec['verdict']} "
                  f"src={rec['source']} orig_len={rec['original_len']} "
                  f"new_len={len(rec['fixed']) if rec['fixed'] else 0} retries={rec['retries']}",
                  flush=True)
    out_fh.close()
    print(f'[audit] done in {time.time()-t0:.0f}s: {dict(stats)}', flush=True)


if __name__ == '__main__':
    main()
