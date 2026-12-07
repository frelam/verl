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


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    # Capability benchmarks are graded here, not by the training reward: they use formats the
    # training graders do not support (HumanEval's call-based check(), BFCL's call string).
    ds = str(data_source or "")
    if _B is not None and ds.startswith("bench_code"):
        return {"score": _B.humaneval_score(solution_str or "", str(ground_truth))}
    if _B is not None and ds.startswith("bench_toolcall"):
        return {"score": _B.bfcl_score(solution_str or "", str(ground_truth))}
    if _H is None:
        return 0.0
    # Train rows carry data_source="reason"; validation rows carry "reason_aime24",
    # "reason_deepmath", ... so that _validate() can report per-set val-core keys.
    if not str(data_source or "").startswith("reason"):
        return 0.0
    src = ""
    if isinstance(extra_info, dict):
        src = extra_info.get("orig_data_source") or ""
    if not src:
        return 0.0
    try:
        res = _H.compute_score(
            src,
            solution_str or "",
            ground_truth,
            extra_info,
            **kwargs,
        )
        return res
    except Exception:  # noqa: BLE001 — mirror the manager's score-0-on-error policy
        return 0.0
