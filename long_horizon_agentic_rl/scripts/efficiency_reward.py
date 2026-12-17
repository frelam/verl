"""Runner reward adapter with task-calibrated reasoning and turn costs.

The penalty uses pilot-derived per-task reference scales and lower-quantile
baselines. The default profile is disabled until those values are calibrated.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _load_profiles(path: str | None) -> dict[str, Any]:
    if not path:
        return {"enabled": False, "tasks": {}}
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load efficiency penalty profiles") from exc
    with Path(path).open(encoding="utf-8") as stream:
        profiles = yaml.safe_load(stream) or {}
    if not isinstance(profiles, dict):
        raise ValueError(f"efficiency profile must be a mapping: {path}")
    return profiles


def efficiency_penalty(
    *,
    task_name: str,
    token_count: int,
    num_turns: int,
    profile: dict[str, Any],
    behavior_counts: dict[str, int] | None = None,
    difficulty: str | None = None,
) -> tuple[float, dict[str, float]]:
    """Return a MiniMax-style capped, task-relative episode penalty."""
    if not profile.get("enabled", False):
        return 0.0, {"efficiency_penalty": 0.0}

    task_profiles = profile.get("tasks", {})
    profile_key = f"{task_name}:{difficulty}" if difficulty else task_name
    task_profile = task_profiles.get(profile_key, task_profiles.get(task_name, task_profiles.get("default")))
    if not isinstance(task_profile, dict):
        raise ValueError(f"no efficiency profile configured for task {task_name!r}")

    token_norm = float(task_profile["L_norm"])
    turn_norm = float(task_profile["N_norm"])
    token_baseline = float(task_profile["q_length"])
    turn_baseline = float(task_profile["q_turns"])
    gamma = float(task_profile.get("gamma", profile.get("gamma", 1.0)))
    coefficient = float(task_profile.get("coefficient", profile.get("coefficient", 0.05)))
    cap = float(task_profile.get("C_max", profile.get("C_max", 0.2)))

    if token_norm <= 0 or turn_norm <= 0 or gamma < 0 or coefficient < 0 or not 0 <= cap < 1:
        raise ValueError(f"invalid efficiency profile for task {task_name!r}")
    if not all(math.isfinite(x) for x in (token_norm, turn_norm, token_baseline, turn_baseline, gamma, coefficient, cap)):
        raise ValueError(f"non-finite efficiency profile for task {task_name!r}")

    token_excess = max(0.0, token_count - token_baseline) / token_norm
    turn_excess = max(0.0, num_turns - turn_baseline) / turn_norm
    behavior_counts = behavior_counts or {}
    behavior_profile = task_profile.get("behavior", profile.get("behavior", {}))
    behavior_cost = 0.0
    metrics = {
        "efficiency_penalty": 0.0,
        "efficiency_token_excess": token_excess,
        "efficiency_turn_excess": turn_excess,
    }
    for signal in ("duplicate_tool_calls", "invalid_tool_calls", "broad_search_actions", "repeated_actions"):
        count = max(0, int(behavior_counts.get(signal, 0)))
        weight = float(behavior_profile.get(signal, 0.0))
        if weight < 0 or not math.isfinite(weight):
            raise ValueError(f"invalid behavior penalty weight {signal}={weight}")
        behavior_cost += count * weight
        metrics[f"{signal}_count"] = float(count)
    penalty = min(cap, coefficient * (token_excess + gamma * turn_excess) + behavior_cost)
    metrics["efficiency_penalty"] = -penalty
    return -penalty, {
        **metrics,
    }


def score_with_efficiency_penalty(
    *,
    data_source: str,
    solution_str: str,
    ground_truth: object,
    extra_info: dict[str, Any],
    efficiency_profile_path: str | None = None,
    **kwargs: Any,
) -> dict[str, float | int | bool]:
    """Preserve uni-agent verifier reward, then add calibrated efficiency cost."""
    from uni_agent.framework.task_runner import score_from_runner_result

    result = score_from_runner_result(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        **kwargs,
    )
    profile = _load_profiles(efficiency_profile_path)
    task_name = str(extra_info.get("efficiency_task_name") or data_source)
    runner_info = extra_info.get("runner_reward_info") or {}
    reward_context = runner_info.get("reward_context") or {}
    behavior_counts = {
        name: int(reward_context.get(name, 0) or 0)
        for name in ("duplicate_tool_calls", "invalid_tool_calls", "broad_search_actions", "repeated_actions")
    }
    penalty, metrics = efficiency_penalty(
        task_name=task_name,
        token_count=int(extra_info.get("efficiency_token_count", 0)),
        num_turns=int(extra_info.get("efficiency_num_turns", 0)),
        profile=profile,
        behavior_counts=behavior_counts,
        difficulty=extra_info.get("efficiency_difficulty"),
    )

    shaped = dict(result)
    base_score = float(shaped["score"])
    # Keep binary verifier outcomes ordered. Failed samples are left unchanged.
    accuracy = shaped.get("acc")
    if accuracy is None:
        accuracy = (runner_info.get("metrics") or {}).get("acc")
    if accuracy is None or float(accuracy) < 1.0:
        penalty = 0.0
        metrics = {key: 0.0 for key in metrics}
    elif not 0.0 <= float(accuracy) <= 1.0:
        raise ValueError(f"expected normalized accuracy in [0, 1], got {accuracy!r}")
    shaped["score"] = base_score + penalty
    shaped.update(metrics)
    shaped["verifier_score"] = base_score
    return shaped


try:
    from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager

    class EfficiencyDAPORewardManager(DAPORewardManager):
        """Expose exact response-token and session-turn counts to the scorer."""

        async def run_single(self, data):
            data = data[-1:]
            item = data[0]
            response_length = item.batch["responses"].shape[-1]
            valid_response_length = int(item.batch["attention_mask"][-response_length:].sum().item())
            num_turns = int(item.non_tensor_batch.get("__num_turns__", [0])[0])
            extra_info = item.non_tensor_batch.get("extra_info", {})
            extra_info["efficiency_token_count"] = valid_response_length
            extra_info["efficiency_num_turns"] = num_turns
            tools_kwargs = item.non_tensor_batch.get("tools_kwargs") or {}
            task = tools_kwargs.get("task") or {}
            extra_info["efficiency_task_name"] = str(task.get("name") or item.non_tensor_batch.get("data_source"))
            metadata = task.get("metadata") or {}
            patch_text = metadata.get("patch")
            changed_lines = 0
            if isinstance(patch_text, str):
                changed_lines = sum(
                    line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
                    for line in patch_text.splitlines()
                )
                for lower, upper in ((0, 10), (10, 50), (50, 200), (200, 500), (500, 10**9)):
                    if lower <= changed_lines < upper:
                        extra_info["efficiency_difficulty"] = f"{lower}-{upper if upper < 10**9 else 'inf'}"
                        break
            return await super().run_single(data)

except ImportError:  # Importing the pure penalty helper does not require VERL.
    EfficiencyDAPORewardManager = None  # type: ignore[assignment,misc]
