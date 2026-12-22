"""Mixed-data reward for the OPD merge run (logging only).

The run's data_source is the teacher-routing key ('tool' / 'reason'), so the
original reasoning reward dispatcher cannot be called directly. This wrapper
re-injects the original source (kept in extra_info.orig_data_source) and calls
the stage-6 reasoning reward, so reasoning rows finally log a real score.

Tool rows are scored inside the agent loop (env reward); by the time the reward
manager runs they already carry reward_score, so this function returns 0 for
them and never overrides it.

use_task_rewards=False in the OPD config: this reward never enters the loss.
"""
import os
import json
import sys

_REWARD_DIR = "/opt/huawei/dataset/lhy/reasoning_RL/verl/examples/reasoning_rl/reward"
if _REWARD_DIR not in sys.path:
    sys.path.insert(0, _REWARD_DIR)
# This file is loaded by path (reward.custom_reward_function.path), so its own directory is NOT
# on sys.path; without this `import bench_rewards` fails silently and every HumanEval/BFCL val
# row scores 0.0 with no 'score' key (which then crashes the val metric aggregation).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import hallucination_compute_score as _H
except Exception:  # noqa: BLE001 — never break the rollout on a scoring import
    _H = None

try:
    import reasoning_judge as _J
except Exception:  # noqa: BLE001
    _J = None

try:
    import bench_rewards as _B
except Exception:  # noqa: BLE001
    _B = None


def _with_aux(payload, solution_str, judge_on=False):
    """Guarantee the length-penalty aux keys on every row.

    ``reward_loop`` takes the aux key set from the first sample of a batch, so a single tool/bench
    row without ``length_chars/length_target/length_penalty`` would drop the keys for the whole
    batch (or crash the collation).  The ``judge_*`` keys have the same constraint once the
    reasoning judge is switched on: tool / bench rows never reach it, so they get the zero
    defaults here."""
    out = dict(payload) if isinstance(payload, dict) else {"score": float(payload or 0.0)}
    out.setdefault("length_chars", len(solution_str or ""))
    out.setdefault("length_target", 0)
    out.setdefault("length_penalty", 0.0)
    if judge_on and _J is not None:
        for key, value in _J.default_aux().items():
            out.setdefault(key, value)
    return out


def _append_score_log(extra_info, payload):
    """Append one JSONL line per training sample: {task_id, score}.

    Data filtering needs per-prompt pass rates, and those are expensive to measure offline
    (73k prompts x n samples). The rollouts already produce them, so every scored train row is
    appended here and the dataset can be filtered from what the run has actually seen.
    The path defaults to rft/rollout_scores.jsonl because the reward runs inside Ray actors, which
    do NOT inherit the driver's environment — an env-only path was silently absent in the workers.
    O_APPEND keeps each ~60-byte line atomic across the 16 worker processes; RFT_SCORE_LOG=off
    disables it.
    """
    path = os.getenv("RFT_SCORE_LOG", "/opt/huawei/dataset/lhy/reasoning_RL/rft/rollout_scores.jsonl")
    if not path or path == "off":
        return
    try:
        rec = {"task_id": (extra_info or {}).get("task_id", ""),
               "score": float(payload.get("score", 0.0))}
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(fd, (json.dumps(rec, ensure_ascii=False) + "\n").encode())
        finally:
            os.close(fd)
    except Exception:  # noqa: BLE001 — never break scoring for bookkeeping
        pass


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    # Capability benchmarks are graded here, not by the training reward: they use formats the
    # training graders do not support (HumanEval's call-based check(), BFCL's call string).
    ds = str(data_source or "")
    judge_on = _J is not None and _J.is_enabled(kwargs.get("reasoning_judge_enable"))
    if _B is not None and ds.startswith("bench_code"):
        return _with_aux({"score": _B.humaneval_score(solution_str or "", str(ground_truth))}, solution_str, judge_on)
    if _B is not None and ds.startswith("bench_toolcall"):
        return _with_aux({"score": _B.bfcl_score(solution_str or "", str(ground_truth))}, solution_str, judge_on)
    if _H is None:
        return _with_aux({"score": 0.0}, solution_str, judge_on)
    # Train rows carry data_source="reason"; validation rows carry "reason_aime24",
    # "reason_deepmath", ... so that _validate() can report per-set val-core keys.
    if not str(data_source or "").startswith("reason"):
        return _with_aux({"score": 0.0}, solution_str, judge_on)
    src = ""
    if isinstance(extra_info, dict):
        src = extra_info.get("orig_data_source") or ""
    if not src:
        return _with_aux({"score": 0.0}, solution_str, judge_on)
    try:
        res = _H.compute_score(
            src,
            solution_str or "",
            ground_truth,
            extra_info,
            **kwargs,
        )
        out = _with_aux(res, solution_str, judge_on)
        # Training rows only (validation uses reason_aime24/...): per-prompt pass rates for filtering.
        if ds == "reason":
            _append_score_log(extra_info, out)
        return out
    except Exception:  # noqa: BLE001 — mirror the manager's score-0-on-error policy
        return _with_aux({"score": 0.0}, solution_str, judge_on)
