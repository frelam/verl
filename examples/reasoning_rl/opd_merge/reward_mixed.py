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
    import bench_rewards as _B
except Exception:  # noqa: BLE001
    _B = None


def _with_aux(payload, solution_str):
    """Guarantee the length-penalty aux keys on every row.

    ``reward_loop`` takes the aux key set from the first sample of a batch, so a single tool/bench
    row without ``length_chars/length_target/length_penalty`` would drop the keys for the whole
    batch (or crash the collation)."""
    out = dict(payload) if isinstance(payload, dict) else {"score": float(payload or 0.0)}
    out.setdefault("length_chars", len(solution_str or ""))
    out.setdefault("length_target", 0)
    out.setdefault("length_penalty", 0.0)
    return out


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    # Capability benchmarks are graded here, not by the training reward: they use formats the
    # training graders do not support (HumanEval's call-based check(), BFCL's call string).
    ds = str(data_source or "")
    if _B is not None and ds.startswith("bench_code"):
        return _with_aux({"score": _B.humaneval_score(solution_str or "", str(ground_truth))}, solution_str)
    if _B is not None and ds.startswith("bench_toolcall"):
        return _with_aux({"score": _B.bfcl_score(solution_str or "", str(ground_truth))}, solution_str)
    if _H is None:
        return _with_aux({"score": 0.0}, solution_str)
    # Train rows carry data_source="reason"; validation rows carry "reason_aime24",
    # "reason_deepmath", ... so that _validate() can report per-set val-core keys.
    if not str(data_source or "").startswith("reason"):
        return _with_aux({"score": 0.0}, solution_str)
    src = ""
    if isinstance(extra_info, dict):
        src = extra_info.get("orig_data_source") or ""
    if not src:
        return _with_aux({"score": 0.0}, solution_str)
    try:
        res = _H.compute_score(
            src,
            solution_str or "",
            ground_truth,
            extra_info,
            **kwargs,
        )
        return _with_aux(res, solution_str)
    except Exception:  # noqa: BLE001 — mirror the manager's score-0-on-error policy
        return _with_aux({"score": 0.0}, solution_str)
