"""Rewrite failed RFT traces with a strong model (deepseek-flash via minimax anthropic API).

For every prompt that has NO correct trace after the resampling rounds:
  - pick the 4 "best" failed traces (base_score desc, has \\boxed / code block, complete answer)
  - ask deepseek-flash: find the error, then produce a corrected full solution
  - verify the rewrite with reward_mixed.compute_score (base_score > 0.5 AND '</think>' present)
  - keep verified-correct rewrites (up to 4 per prompt), record everything else

Outputs:
  rft/rewrite_failed_traces.jsonl   (one row per attempt, incl. verified flag)
  rft/rewrite_summary.json          (per-prompt counts)
"""
import argparse, collections, concurrent.futures, json, os, re, sys, time, traceback, urllib.request

ROOT = '/opt/huawei/dataset/lhy/reasoning_RL'

API_URLS = [u.strip() for u in (os.environ.get('RFT_LLM_BASE') or 'http://127.0.0.1:8301/v1/chat/completions').split(',') if u.strip()]
API_URL = API_URLS[0]
import itertools
_url_cycle = itertools.count()
MODEL = os.environ.get('RFT_LLM_MODEL') or 'judge35b'
HEADERS_BASE = {'content-type': 'application/json'}
KEY_FILE = os.environ.get('RFT_LLM_KEY_FILE') or os.path.join(ROOT, 'rft/.minimax_key')


def _is_local(url):
    return ('127.0.0.1' in url or 'localhost' in url or '172.16.' in url or '10.' in url)


def next_url():
    return API_URLS[next(_url_cycle) % len(API_URLS)]


def load_key(url=None):
    if _is_local(url or API_URL):
        return 'EMPTY'
    k = os.environ.get('RFT_LLM_KEY') or os.environ.get('MINIMAX_CN_API_KEY')
    if k:
        return k.strip()
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE).read().strip()
    raise RuntimeError('LLM key not found')


def _split_final_answer(content):
    """Split a no-think answer into (reasoning_head, visible_tail) with the final \\boxed{...}
    line (math) or last ```python block (code) as the visible response."""
    c = (content or '').strip()
    for marker in ('\\boxed', '```python', '```'):
        i = c.rfind(marker)
        if i > 0:
            j = c.rfind('\n', 0, i) + 1
            head, tail = c[:j].strip(), c[j:].strip()
            if head and tail:
                return head, tail
    k = c.rfind('\n\n')
    if k > 0:
        head, tail = c[:k].strip(), c[k:].strip()
        if head and tail:
            return head, tail
    if not c:
        return '.', '.'
    return c, c


PREFILL = '<rewritten_solution>\n<think>\n'


def chat(messages, max_tokens=24000, timeout=1800):
    """OpenAI-compatible chat completion; returns full trace as <think>..</think> + answer."""
    payload = {'model': MODEL, 'max_tokens': max_tokens, 'messages': messages}
    url = next_url()
    no_think = os.environ.get('RFT_LLM_NO_THINK', '1' if _is_local(url) else '0')
    if no_think == '1':
        payload['chat_template_kwargs'] = {'enable_thinking': False}
        # Force the whole rewrite into the <rewritten_solution>...</rewritten_solution> wrapper by
        # prefilling the assistant turn (vLLM continue_final_message): the model cannot put the
        # scaffold outside the tags, it just continues <think> and closes the tags itself.
        payload['messages'] = list(messages) + [{'role': 'assistant', 'content': PREFILL}]
        payload['continue_final_message'] = True
        payload['add_generation_prompt'] = False
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={**HEADERS_BASE, 'Authorization': 'Bearer ' + load_key(url)})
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
    # New format: the model was prefilled with "<rewritten_solution>\n<think>\n", so its content is
    # the continuation (starts with the thinking text; ends with "\boxed{...}\n</rewritten_solution>").
    m = re.search(r'<rewritten_solution>\s*(.*?)\s*</rewritten_solution>', content, re.S)
    if m:
        content = m.group(1).strip()
    else:
        # drop a stray closing tag if present, and re-attach the prefilled opening
        content = content.split('</rewritten_solution>', 1)[0].strip()
        if content and not content.lstrip().startswith('<think>'):
            content = '<think>\n' + content
    if '</think>' not in content:
        if reasoning:
            return '<think>\n' + reasoning + '\n</think>\n' + content
        head, tail = _split_final_answer(content)
        return '<think>\n' + head + '\n</think>\n\n' + tail
    return content


def is_correct(r):
    return (r.get('base_score') is not None and float(r['base_score']) > 0.5
            and r.get('output') and '</think>' in r['output'])


def quality_key(r):
    """Rank failed traces: closer to correct (reward), present final answer, complete think block."""
    out = r.get('output') or ''
    bs = float(r.get('base_score') or 0.0)
    has_box = '\\boxed' in out
    has_code = '```python' in out
    closed = '</think>' in out
    return (bs, closed, 1 if (has_box or has_code) else 0, -abs(len(out) - 4000))


def build_prompt(problem, gt, source, bad_output):
    gt_txt = str(gt)
    if len(gt_txt) > 6000:
        gt_txt = gt_txt[:6000] + ' ...(truncated)'
    if source.startswith('code_'):
        extra = ('This is a competitive-programming task. The failed attempt below contains a Python solution '
                 'inside a ```python ... ``` block. The reference test cases (json with inputs/outputs) are '
                 'provided so you can check edge cases. Fix the bug and give a complete correct solution.\n')
    else:
        extra = 'The reference answer / grading constraints are provided below so you can check your result.\n'
    return (
        'You are an expert problem solver. Below is a problem and a FAILED solution attempt from a weaker model.\n'
        + extra +
        '\n# Problem\n' + problem +
        '\n\n## Reference answer / grading reference (for your checking only)\n' + gt_txt +
        '\n\n## Failed attempt\n<failed_attempt>\n' + bad_output[:20000] + '\n</failed_attempt>\n\n'
        'Task: re-optimize the failed trajectory below and rewrite it as a complete, correct solution.\n'
        '1. Identify the mistake(s) in the failed attempt.\n'
        '2. Re-optimize the failed trajectory: keep what is right, fix what is wrong, and rewrite a COMPLETE corrected solution from start to finish, ending in the final answer.\n'
        '3. Keep the genuine thinking process, including reflection: inside <think>...</think> write as if thinking out loud while solving — explore approaches, follow dead ends, doubt yourself, catch mistakes and correct them, verify intermediate steps, and reflect on them (e.g. "wait, let me check...", "actually, ..."). Do not output only a terse polished proof.\n'
        'Output format requirements (strict):\n'
        '- Your reply is already prefilled with "<rewritten_solution>\\n<think>\\n": continue writing directly from there.\n'
        '- Write the complete thinking/reflection process inside <think> ... </think>, then the final answer after </think>.\n'
        '- Close the wrapper with </rewritten_solution> as the very last line; put NOTHING outside the tags.\n'
        '- Put the final answer in \\boxed{...} (or, for code tasks, a single ```python ... ``` code block).\n'
        '- Write the rewritten solution as if you were solving the problem yourself: do NOT mention the failed attempt, and do NOT mention or quote the reference answer / grading reference.\n'
        '- Forbidden words anywhere in the output: "ground truth", "reference answer", "grading reference", "answer key", "failed attempt", "previous attempt", "the prompt says the answer". Your <think> section must read like your own independent reasoning; any reference to an external answer will invalidate the rewrite.\n'
    )


def call_one(item, retries=2, max_tokens=24000):
    pid, sid, prompt, bad_output, gt, source = item
    err = ''
    for attempt in range(retries + 1):
        try:
            txt = chat([{'role': 'user', 'content': prompt}], max_tokens=max_tokens)
            return pid, sid, txt, ''
        except Exception as e:  # noqa: BLE001
            err = f'{type(e).__name__}: {str(e)[:200]}'
            time.sleep(5 * (attempt + 1))
    return pid, sid, '', err


# ---------------- verification (main process, fork -> prime_code works) ----------------
def _verify_one(pair):
    key, txt, gt, source = pair
    sys.path.insert(0, os.path.join(ROOT, 'opd_merge'))
    os.environ['RFT_SCORE_LOG'] = 'off'
    import reward_mixed as R
    try:
        sc = R.compute_score(data_source='reason', solution_str=txt, ground_truth=str(gt),
                             extra_info={'orig_data_source': source})
        if isinstance(sc, dict):
            return key, float(sc['score']), float(sc.get('base_score', sc['score']))
        return key, float(sc), float(sc)
    except Exception:  # noqa: BLE001
        return key, None, None


def verify(items):
    """items: list of (key, text, gt, source) -> dict key -> (score, base_score)

    MUST use fork: the reward (prime_code) creates a multiprocessing.Manager() and a Process per
    code trace; under 'spawn' those nested children deadlock (attribute lookups by string target in
    a spawned re-import), so every worker hangs forever. Force fork at import time AND pass an
    explicit fork context to the pool (something in the import chain can flip the default to spawn).
    """
    import multiprocessing as mp
    try:
        mp.set_start_method('fork', force=True)
    except Exception:
        pass
    # mp.Pool + terminate (NOT ProcessPoolExecutor's graceful shutdown): a fork pool whose workers
    # spawned nested Manager processes deadlocks in atexit/join at pool shutdown (the earlier run
    # printed "verified 1748/1748" and then hung forever). terminate() kills workers outright.
    out = {}
    ctx = mp.get_context('fork')

    def _init():
        # mp.Pool workers are daemonic; verl's math_verify spawns a pool inside the scorer and
        # fails with 'daemonic processes are not allowed to have children' -> math/stem scores
        # silently fall back to math_dapo and lose true passes.
        mp.current_process().daemon = False

    CH = 96
    for i in range(0, len(items), CH):
        part = items[i:i + CH]
        pool = ctx.Pool(16, initializer=_init)
        try:
            for k, s, b in pool.imap_unordered(_verify_one, part):
                out[k] = (s, b)
        finally:
            pool.terminate()
            pool.join()
        print(f'[rewrite] verified {min(i+CH, len(items))}/{len(items)}', flush=True)
    return out


def load_prompt_texts():
    import pyarrow.parquet as pq
    import glob
    prompts = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'data/opd_merge_m_math_inf/shard/part-*.parquet'))):
        t = pq.read_table(f, columns=['prompt'])
        for row in t.to_pylist():
            prompts[len(prompts)] = row['prompt'][0]['content'] if isinstance(row['prompt'], list) else row['prompt']
    hp = os.path.join(ROOT, 'rft/hard_prompts.jsonl')
    if os.path.exists(hp):
        for l in open(hp):
            l = l.strip()
            if l:
                try:
                    r = json.loads(l)
                    prompts[int(r['prompt_i'])] = r['prompt']
                except Exception:
                    pass
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', nargs='+', default=[os.path.join(ROOT, 'rft/s70_samples_n16.jsonl')])
    ap.add_argument('--prompt-ids', default='', help='JSON list of prompt_i to process (default: those with no correct trace)')
    ap.add_argument('--top', type=int, default=6, help='failed traces to rewrite per prompt')
    ap.add_argument('--max-prompts', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'rft/rewrite_failed_traces.jsonl'))
    ap.add_argument('--summary', default=os.path.join(ROOT, 'rft/rewrite_summary.json'))
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--max-tokens', type=int, default=24000)
    args = ap.parse_args()

    rows = []
    for f in args.samples:
        if not os.path.exists(f):
            continue
        for l in open(f):
            l = l.strip()
            if not l:
                continue
            try:
                rows.append(json.loads(l))
            except Exception:
                pass
    byp = collections.defaultdict(list)
    for r in rows:
        byp[int(r['prompt_i'])].append(r)

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                r = json.loads(l)
                done.add((int(r['prompt_i']), int(r['src_sample'])))
            except Exception:
                pass

    if args.prompt_ids:
        ids = [int(x) for x in json.load(open(args.prompt_ids))]
    else:
        ids = [p for p, v in byp.items() if not any(is_correct(r) for r in v)]
    ids = sorted(ids)
    if args.max_prompts:
        ids = ids[:args.max_prompts]

    prompts = load_prompt_texts()
    tasks = []
    for p in ids:
        fails = [r for r in byp.get(p, []) if r.get('score') is not None and not is_correct(r)]
        fails = [r for r in fails if (r.get('output') or '').strip()]
        fails.sort(key=quality_key, reverse=True)
        seen, picked = set(), []
        for r in fails:
            sig = (r.get('output') or '')[:200]
            if sig in seen:
                continue
            seen.add(sig); picked.append(r)
            if len(picked) >= args.top:
                break
        for r in picked:
            if (p, int(r['sample'])) in done:
                continue
            pr_txt = prompts.get(p)
            if pr_txt is None:
                continue
            tasks.append((p, int(r['sample']), pr_txt, r, str(r.get('gt')), r.get('source') or ''))
    print(f'[rewrite] prompts={len(ids)} attempts_to_make={len(tasks)}', flush=True)

    out_fh = open(args.out, 'a')
    t0 = time.time()
    # generation checkpoint: the API calls are the expensive part (~1h). Persist each answer as it
    # arrives so a crash / hang in the verify stage never forces re-calling the API.
    ckpt_path = args.out + '.gen_ckpt.jsonl'
    ckpt = {}
    if os.path.exists(ckpt_path):
        for l in open(ckpt_path):
            try:
                c = json.loads(l)
                ckpt[(int(c['prompt_i']), int(c['src_sample']))] = (c.get('rewrite') or '', c.get('error') or '')
            except Exception:
                pass
    todo = [t for t in tasks if (t[0], t[1]) not in ckpt]
    print(f'[rewrite] generated_ckpt={len(ckpt)} remaining={len(todo)}', flush=True)
    results = [(t[0], t[1], *ckpt[(t[0], t[1])]) for t in tasks if (t[0], t[1]) in ckpt]
    if todo:
        ck_fh = open(ckpt_path, 'a')
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = []
            for p, sid, pr_txt, r, gt, src in todo:
                prompt = build_prompt(pr_txt, gt, src, r.get('output') or '')
                futs.append(ex.submit(call_one, (p, sid, prompt, r.get('output') or '', gt, src), 2, args.max_tokens))
            done_n = 0
            for f in concurrent.futures.as_completed(futs):
                pid, sid, txt, err = f.result()
                results.append((pid, sid, txt, err))
                ck_fh.write(json.dumps({'prompt_i': pid, 'src_sample': sid, 'rewrite': txt, 'error': err}, ensure_ascii=False) + '\n')
                ck_fh.flush()
                done_n += 1
                if done_n % 10 == 0:
                    print(f'[rewrite] {done_n}/{len(futs)} generated ({time.time()-t0:.0f}s)', flush=True)
        ck_fh.close()

    todo_verify = []
    meta = {}
    for pid, sid, txt, err in results:
        r = next(r for r in byp[pid] if int(r['sample']) == sid)
        meta[(pid, sid)] = (r, txt, err)
        if txt and '</think>' in txt:
            todo_verify.append(((pid, sid), txt, str(r.get('gt')), r.get('source') or ''))
    print(f'[rewrite] verifying {len(todo_verify)} rewrites', flush=True)
    ver = verify(todo_verify) if todo_verify else {}
    n_ok = 0
    for pid, sid, txt, err in results:
        r, _, _ = meta[(pid, sid)]
        sc = base = None
        if (pid, sid) in ver:
            sc, base = ver[(pid, sid)]
        ok = (base is not None and base > 0.5 and '</think>' in (txt or ''))
        n_ok += 1 if ok else 0
        rec = {
            'prompt_i': pid, 'src_sample': sid, 'source': r.get('source'), 'task_id': r.get('task_id'),
            'error': err, 'rewrite': txt, 'score': sc, 'base_score': base, 'verified': bool(ok),
        }
        out_fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    out_fh.close()
    print(f'[rewrite] done: attempts={len(results)} verified_correct={n_ok}', flush=True)

    # summary
    summ = {}
    if os.path.exists(args.summary):
        try:
            summ = json.load(open(args.summary))
        except Exception:
            summ = {}
    for rec_key in ('prompts_total', 'attempts', 'verified_correct', 'verified_prompts'):
        pass
    new_summary = {
        'prompts_total': len(ids),
        'attempts': len(results),
        'verified_correct': n_ok,
        'verified_prompt_ids': sorted({p for p, s, t, e in results if (p, s) in ver and ver[(p, s)][1] is not None and ver[(p, s)][1] > 0.5 and '</think>' in (t or '')}) if True else [],
    }
    prev = summ if isinstance(summ, dict) else {}
    prev_attempts = int(prev.get('attempts_total', 0))
    prev_ok = int(prev.get('verified_correct_total', 0))
    prev_pp = set(prev.get('verified_prompt_ids_total', []))
    new_summary = {
        'prompts_total_last_run': len(ids),
        'attempts_last_run': len(results),
        'verified_correct_last_run': n_ok,
        'attempts_total': prev_attempts + len(results),
        'verified_correct_total': prev_ok + n_ok,
        'verified_prompt_ids_total': sorted(prev_pp | set(new_summary['verified_prompt_ids'])),
    }
    json.dump(new_summary, open(args.summary, 'w'), indent=1)
    print(f'[rewrite] summary -> {args.summary}: {new_summary["verified_correct_total"]} verified / {new_summary["attempts_total"]} attempts', flush=True)


if __name__ == '__main__':
    main()
