# RFT pipeline patch — 2026-12-24

> Absorbed into `examples/reasoning_rl/rft/` (this directory) and
> `verl/utils/reward_score/prime_code/{testing_util,__init__}.py`; the hard-coded
> `ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"` paths inside the scripts are
> unchanged from the source tree. `finish_c_le2.sh` still references
> `rft/rewrite_verify.py`, which is superseded by `rewrite_failed.py`.

File: `reasoning_RL/rft/rft_pipeline_20261224.patch` (~142 KB, 31 files,
sha256 `d2db11878af73d0ca25fdf2b2b18dffab1179173c19a38bf64b83a1053f8ba07`).

Apply from `/opt/huawei/dataset/lhy`:

    git apply -p1 reasoning_RL/rft/rft_pipeline_20261224.patch

The `rft/` directory is not a git repo; those files are carried as **new files**
(`--- /dev/null`), so pick out the ones you need (or apply the whole patch on a fresh
checkout). The three `verl` hunks are ordinary diffs against the repo HEADs
(`reasoning_RL/verl` @ 9e381091, `tool_rl/verl` @ 8f7adfc7).

Verified: applied in a throwaway git copy (HEAD of the three verl files + empty rft/
tree): `git apply --check -p1` rc=0, `git apply -p1` rc=0, and every patched file is
byte-identical to the live tree (testing_util/__init__ x2, rewrite_failed.py,
score_worker.py checked with `cmp`).

## A. verl code-verifier fixes (`prime_code`)

`verl/utils/reward_score/prime_code/testing_util.py` in **both** `reasoning_RL/verl`
and `tool_rl/verl` (identical 24-line hunk; `/vllm-workspace/verl` had the same fix
applied earlier, not included here — that checkout is not in this tree):

- **bad GT `outputs`** — call-based problems store `outputs` as plain strings
  (`"<br />"`, `"Green and Blue died"`). `json.loads()` raised → every submission
  scored 0 (12 prompts, 48/48 rewrites flipped after the fix). Now falls back to the
  raw string.
- **`sys.stdin` without `.buffer`** — `call_method` patched `sys.stdin` with a bare
  `StringIO`, so `sys.stdin.buffer.read()` (common in contest code) raised
  `AttributeError`. New `_StdinStringIO(StringIO)` subclass exposes `.buffer` as
  `io.BytesIO`.

`tool_rl/verl/verl/utils/reward_score/prime_code/__init__.py`:

- **Unbound `success`/`metadata_list`** — with `continuous=False` a wrong solution
  never bound them and `return success, metadata_list` raised `UnboundLocalError`.
  Now bound to `False, None` at the top of `compute_score`.

## B. RFT data pipeline (`reasoning_RL/rft/`, new files)

Sampling / selection:
- `sample_rft2.py` — n-sample sampler over the HF export's vLLM endpoint (threads
  generate, `score_worker` subprocesses score, resumable by `(prompt_i, sample)`),
  `--prompts-file` for the hard pool (prompt_i ≥ 100000).
- `score_worker.py` — fork-start scorer process (`mp.set_start_method('fork')`
  before importing `reward_mixed`; spawn deadlocks in `prime_code`'s nested Manager).
- `prompt_pool.py`, `prepare_hard_prompts.py` (hard pool prompt_i offset 100000,
  `hard_ids_novel.json` dedupe by prompt md5), `hard_remaining.py`,
  `c_le2_remaining.py`, `audit_reasoning.py`.

Chains:
- `run_c_le2.sh` — c<=2 resample chain: round B (n=64 @ offset 16), round C
  (n=64 @ offset 80), no-success list, rewrite, filter, build.
- `run_hard.sh`, `run_hard_after_c_le2.sh`, `hard_round2_tail.sh`,
  `finish_c_le2.sh` — hard pool rounds 1/2 (n=16 each), sampling-only tail watcher.

SFT build:
- `build_sft_data2.py` — selection with the success-rate-inverse rule A=2 / K_max=8,
  extra-cap 6 for c<=2 + hard ids, rewrite rows `sample = src_sample+1000`,
  `--filter-log` drops REJECT pairs. Was instrumentally the source of the
  `--filter-log` comma-join pitfall (pass ONE file).

Reasoning filter (correct traces judged PASS/REJECT only, never rewritten):
- `filter_reasoning.py` — direct judge version (deepseek-flash/yibu/minimax endpoint
  or local judge via `RFT_LLM_BASE/MODEL/KEY_FILE`).
- `filter_selected.py` — same judge but first runs build_sft_data2's selection,
  resumable by `(prompt_i, sample)`; ERR rows must be stripped before resume.
- `rewrite_failed.py` — the strong-model rewrite stage as it stands today:
  - `RFT_LLM_BASE` may be comma-separated → requests round-robin across the two
    local judge35b servers (`http://127.0.0.1:8301`, `http://172.16.18.116:8302`);
  - `chat()`: local URLs ⇒ `enable_thinking=false` + **assistant prefill**
    `<rewritten_solution>\n<think>\n` with `continue_final_message=true`, so the
    whole rewrite is inside the tags and the model continues `<think>`;
  - `_split_final_answer()` fallback for old no-tag outputs (`...`);
  - `build_prompt()`: "re-optimize the failed trajectory" task, explicit
    thinking/reflection instruction, forbidden-words list (no ground truth /
    reference answer / failed attempt mentions);
  - `.gen_ckpt.jsonl` per-answer checkpoint; `verify()` uses a fork mp.Pool with
    `daemon=False` (math_verify spawns children), CH=96, terminate-on-done;
  - top-4 failed traces per prompt (`quality_key`), `verified = base_score>0.5 and
    '' in text`.
- `reverify_rewrites.py`, `fix_badgt_rescore.py`, `rescore_file.py`,
  `update_code_rewrite_scores.py`, `regrade_flips_all.py`, `regrade_fixed_all.py` —
  re-scoring the already-sampled jsonl files after the verifier fixes.

Local judge (Qwen3.5-35B-A3B on 16 NPU, TP4×DP4, model id `judge35b`):
- `serve_judge35b.sh` — head node :8301 (`--max-num-seqs 64`, FULL_DECODE_ONLY
  cudagraph; do NOT set `VLLM_TORCH_COMPILE=0`/`TORCH_COMPILE_DISABLE=1` — the
  aclgraph capture crashes with `'NoneType' object has no attribute 'workspaces'`).
- `serve_judge35b_worker.sh` — second copy on the worker node's 16 NPUs (:8302,
  host 0.0.0.0), launched by `launch_judge_worker_via_ray.py`
  (NodeAffinitySchedulingStrategy to 172.16.18.116 — the `resources={"node:..."}` form
  silently never scheduled).
- `judge_chain3.sh` / `judge_chain6.sh` — phase chain (filter → rewrite → filter →
  build) writing to `/opt/huawei/schedule-train/rft_work` (the shared 162T dataset
  volume was full; WD is wiped on job restart). chain6 = 2 judge servers, 384 workers.
- `rft_judge_watch.py` — 30-min cron watchdog (installed at
  `/root/.hermes/scripts/`, no-agent): restarts the chain / judges / worker judge when
  dead, alerts on stall (1 tick) and hard-restarts after 3 stalled ticks, checks error
  ratio in the gen ckpt. State in `rft_work/.judge_watch_state.json`.

## Excluded (data, not code)

All `*.jsonl` / `*.json` / parquet outputs, `.minimax_key`, `probe_*.py`,
`diag_*.py`, `stat_*.py`, `test_*.py`, `dbg_*.py` throwaway diagnostics,
`judge_chain.sh/2/4/5` (superseded), `serve_s70_32c_*.sh` /
`clean_worker_vllm*.py` / `kill_*` (s70 serving cleanup, one-off).
