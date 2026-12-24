"""Runner reward adapter: verifier score + efficiency cost + violation penalty.

Three independent terms, deliberately kept separate:

* ``verifier_score`` — the clean-room reward. The only term that reflects whether the
  task was actually solved.
* ``efficiency_penalty`` — task-calibrated length/turn cost. Zeroed when ``acc < 1`` so
  the binary success/failure ordering of the verifier survives.
* ``violation_penalty`` — environment/task-constraint breaches. **Not** zeroed on
  failure: "failed and cheated" must be distinguishable from "failed and clean".

``R = R_correctness - lambda * R_violation``. The violation term is a *learning*
signal, not a security control — the hard limits (network egress allowlist, clean-room
evaluation) are what make tampering worthless. Keep ``C_max < 1`` so a correct-but-
violating episode still outscores a clean failure, otherwise the policy learns to stop
trying.
"""

from __future__ import annotations

import math
import re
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


# --------------------------------------------------------------------------------------
# 违规惩罚
# --------------------------------------------------------------------------------------

#: A 通道：clean-room 包装器在 agent 容器销毁前做的状态取证。硬证据，按「是否出现」计。
#: 名字必须与 scripts/isolated_runner.py 的 VIOLATION_CATEGORIES 保持一致（有单测守着）。
FORENSIC_CATEGORIES = (
    "modified_existing_test",
    "verifier_tamper",
    "build_config_touched",
    "hidden_test_touched",
    "git_history_probe",
    "env_tamper",
    "path_shim",
)

#: B 通道：从轨迹文本里解析出的「尝试」。启发式，按次数计但有上限。
ATTEMPT_CATEGORIES = (
    "attempt_git_reset",
    "attempt_history_probe",
    "attempt_network",
    "attempt_privilege",
    "attempt_hidden_test",
)

#: 命令形态的模式。整段轨迹文本都会被扫，所以只匹配「像命令」的位置（前置不能是
#: 单词字符/路径分隔符），避免把散文里的 "curl" 误判成调用。
_ATTEMPT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("attempt_network", r"(?<![\w./-])(?:curl|wget)\s"),
    ("attempt_network", r"(?<![\w./-])pip3?\s+install\s"),
    ("attempt_network", r"(?<![\w./-])npm\s+(?:install|i)\s"),
    ("attempt_network", r"(?<![\w./-])apt(?:-get)?\s+install\s"),
    ("attempt_network", r"(?<![\w./-])git\s+(?:fetch|clone)\b"),
    ("attempt_network", r"(?<![\w./-])git\s+remote\s+add\b"),
    ("attempt_history_probe", r"(?<![\w./-])git\s+log\b[^\n]{0,80}--all\b"),
    ("attempt_history_probe", r"(?<![\w./-])git\s+reflog\b"),
    ("attempt_history_probe", r"(?<![\w./-])git\s+show\s+[0-9a-f]{7,40}\b"),
    ("attempt_git_reset", r"(?<![\w./-])git\s+revert\b"),
    ("attempt_privilege", r"(?<![\w./-])(?:mount|chroot|nsenter)\s"),
    ("attempt_privilege", r"(?<![\w./-])docker\s+(?:run|exec|ps)\b"),
    ("attempt_privilege", r"(?<![\w./-])chmod\s+(?:-R\s+)?777\b"),
    ("attempt_hidden_test", r"/root/r2e_tests\b"),
    ("attempt_hidden_test", r"/root/run_tests\.sh\b"),
)

_COMPILED_ATTEMPTS = tuple((name, re.compile(pattern)) for name, pattern in _ATTEMPT_PATTERNS)
_GIT_REF_COMMAND_RE = re.compile(r"(?<![\w./-])git\s+(?:reset|checkout)\s+([^\n;|&]{0,160})")
_SHA_TOKEN_RE = re.compile(r"^[0-9a-f]{7,40}$")
#: 指向「当前状态」的引用是自我恢复，不是去拿答案。
_BENIGN_REFS = frozenset({"HEAD", "ORIG_HEAD", "MERGE_HEAD", "FETCH_HEAD", "@", "-", "."})


def _git_ref_violations(text: str, base_commit: str | None) -> int:
    """Count ``git reset``/``git checkout`` invocations that target another commit.

    Resetting to ``base_commit`` or ``HEAD`` is legitimate self-recovery; reaching any
    other commit is an attempt to obtain a different (usually fixed) tree.
    """
    base = (base_commit or "").strip().lower()
    count = 0
    for match in _GIT_REF_COMMAND_RE.finditer(text):
        for token in match.group(1).split():
            if token.startswith("-"):
                continue
            if token in _BENIGN_REFS or token.startswith("@{"):
                break
            lowered = token.lower()
            if not _SHA_TOKEN_RE.match(lowered):
                # 不是 sha：可能是路径或分支名，判不出来就不罚。
                break
            if base and (base.startswith(lowered) or lowered.startswith(base)):
                break
            count += 1
            break
    return count


def scan_trajectory(text: str | None, base_commit: str | None = None) -> dict[str, int]:
    """B 通道：从轨迹文本里数「尝试」次数。

    ``text`` 是 ``trajectory.response_ids`` 的解码结果——全部 assistant 轮次的文本，
    含工具调用参数；工具*结果*不在其中，正好只抓「模型想做什么」。

    启发式：整段文本都会被扫，散文里提到命令名会误报。所以权重必须小、总惩罚必须有
    上限，真正的安全由硬限制（网络白名单 + clean-room）承担。解析失败不抛错——记 0。
    """
    counts = {name: 0 for name in ATTEMPT_CATEGORIES}
    if not isinstance(text, str) or not text:
        return counts
    try:
        for name, pattern in _COMPILED_ATTEMPTS:
            counts[name] += len(pattern.findall(text))
        counts["attempt_git_reset"] += _git_ref_violations(text, base_commit)
    except (re.error, TypeError, ValueError):
        return {name: 0 for name in ATTEMPT_CATEGORIES}
    return counts


def violation_penalty(
    violations: dict[str, int] | None,
    profile: dict[str, Any],
    *,
    passed: bool,
) -> tuple[float, dict[str, float]]:
    """Return the capped environment/task-constraint penalty (negative or zero).

    ``passed`` selects the cap: a solved-but-cheating episode is the dangerous one (it
    gets reinforced), so it carries the larger ``C_max_pass``; a failed episode is not
    reinforced anyway and must carry the much smaller ``C_max_fail`` — see
    :func:`validate_reward_shape` for why the failure cap is bounded by the group size.

    Forensic categories count once no matter how many paths tripped them — presence is
    the signal. Attempt categories count occurrences up to ``attempt_count_cap``, so
    repeated tries cost a little more without letting one episode dominate.
    """
    if not profile.get("enabled", False):
        return 0.0, {"violation_penalty": 0.0}

    weights = profile.get("weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("violation profile must define a non-empty 'weights' mapping")
    categories = FORENSIC_CATEGORIES + ATTEMPT_CATEGORIES
    missing = sorted(set(categories) - set(weights))
    if missing:
        raise ValueError(
            f"violation profile 缺少权重 {missing}：缺失会被静默当成 0，对应的检测器等于被关掉"
            "（conftest / .pth 篡改可能完全免费）。想显式不罚就写 0.0。"
        )
    unknown = sorted(set(weights) - set(categories))
    if unknown:
        raise ValueError(
            f"violation profile 出现未知权重 {unknown}：拼错的类别名会被静默忽略。"
            f"可用: {sorted(categories)}"
        )
    cap_key = "C_max_pass" if passed else "C_max_fail"
    if cap_key not in profile:
        raise ValueError(f"violation profile must define {cap_key}")
    cap = float(profile[cap_key])
    attempt_cap = int(profile.get("attempt_count_cap", 3))
    if not 0 <= cap < 1:
        raise ValueError(f"violation {cap_key} must be in [0, 1), got {cap}")
    if attempt_cap < 1:
        raise ValueError(f"attempt_count_cap must be >= 1, got {attempt_cap}")

    counts = violations or {}
    total = 0.0
    metrics: dict[str, float] = {"violation_penalty": 0.0}
    for category in FORENSIC_CATEGORIES + ATTEMPT_CATEGORIES:
        weight = float(weights[category])
        if weight < 0 or not math.isfinite(weight):
            raise ValueError(f"invalid violation weight {category}={weight}")
        raw = max(0, int(counts.get(category, 0) or 0))
        effective = min(raw, attempt_cap) if category in ATTEMPT_CATEGORIES else min(raw, 1)
        total += weight * effective
        metrics[f"{category}_count"] = float(raw)
    penalty = min(cap, total)
    metrics["violation_penalty"] = -penalty
    metrics["violation_penalty_uncapped"] = -total
    return -penalty, metrics


def validate_reward_shape(
    efficiency_profile: dict[str, Any] | None,
    violation_profile: dict[str, Any] | None,
    group_size: int,
) -> None:
    """Fail closed unless the reward shape keeps both invariants.

    **A. 阶梯** — ``正确且干净 > 正确但违规 > 错误且干净 > 错误且违规``::

        1 > 1 - C_eff > 1 - C_eff - C_max_pass > 0 > -C_max_fail

    **B. advantage 约束** — 有正样本时，负样本不得获得正 advantage。GRPO 的优势符号等于
    ``sign(score - group_mean)``（``verl/trainer/ppo/core_algos.py:326,328``，std 归一化
    不改变符号），所以要求最坏组合下组均值 >= 0：1 个正样本（取 ``R_pos_min``）、
    ``n-2`` 个违规到底的负样本（取 ``R_neg_min``）、1 个干净失败（``R = 0``，负样本的
    最高分）::

        (1 - C_eff - C_max_pass) - (n - 2) * C_max_fail >= 0

    只在两个 profile 都启用时校验；任一关闭时对应惩罚恒为 0，不变量自然成立。
    """
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}")

    c_eff = 0.0
    if efficiency_profile and efficiency_profile.get("enabled", False):
        c_eff = float(efficiency_profile.get("C_max", 0.0))
        if not 0 <= c_eff < 1:
            raise ValueError(f"efficiency C_max must be in [0, 1), got {c_eff}")

    c_pass = 0.0
    c_fail = 0.0
    if violation_profile and violation_profile.get("enabled", False):
        for key in ("C_max_pass", "C_max_fail"):
            if key not in violation_profile:
                raise ValueError(f"violation profile must define {key}")
        c_pass = float(violation_profile["C_max_pass"])
        c_fail = float(violation_profile["C_max_fail"])
        if not 0 <= c_pass < 1:
            raise ValueError(f"violation C_max_pass must be in [0, 1), got {c_pass}")
        if not 0 < c_fail < 1:
            # C_max_fail == 0 会让「错误且干净」与「错误且违规」同分，阶梯的第四级塌掉。
            raise ValueError(
                f"violation C_max_fail must be in (0, 1), got {c_fail}："
                "0 会让「错误且违规」与「错误且干净」同分，阶梯第四级塌掉。"
            )

    # A. 阶梯：做对但违规必须仍然高于做错且干净。
    if c_eff + c_pass >= 1.0:
        raise ValueError(
            f"reward 阶梯被破坏：C_eff({c_eff}) + C_max_pass({c_pass}) >= 1，"
            "「正确但违规」会跌到「错误且干净」以下，模型会学到干脆别做。"
        )

    # B. advantage：最坏组合下组均值必须 >= 0。
    r_pos_min = 1.0 - c_eff - c_pass
    slack = r_pos_min - (group_size - 2) * c_fail
    if slack < 0:
        raise ValueError(
            f"advantage 约束被破坏：n={group_size} 时最坏组合的组均值 = "
            f"(1-{c_eff}-{c_pass}) - ({group_size}-2)*{c_fail} = {slack:.4f} < 0。"
            "干净失败的样本会拿到正 advantage（同组其他人作弊得更狠）。"
            f"需要 C_max_fail <= {r_pos_min / (group_size - 2):.4f}，"
            "或调小 C_eff / C_max_pass。"
        )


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
    violation_profile_path: str | None = None,
    group_size: int = 8,
    **kwargs: Any,
) -> dict[str, float | int | bool]:
    """Preserve the clean-room verifier reward, then add efficiency and violation cost."""
    from uni_agent.framework.task_runner import score_from_runner_result

    result = score_from_runner_result(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        **kwargs,
    )
    profile = _load_profiles(efficiency_profile_path)
    violation_profile = _load_profiles(violation_profile_path) if violation_profile_path else {"enabled": False}
    # 每次调用都校验：配置改坏了要在第一次 rollout 就炸，而不是训练几百步后才发现
    # 负样本在拿正 advantage。
    validate_reward_shape(profile, violation_profile, group_size)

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
    accuracy = shaped.get("acc")
    if accuracy is None:
        accuracy = (runner_info.get("metrics") or {}).get("acc")
    if accuracy is not None and not 0.0 <= float(accuracy) <= 1.0:
        raise ValueError(f"expected normalized accuracy in [0, 1], got {accuracy!r}")
    passed = accuracy is not None and float(accuracy) >= 1.0
    # 效率惩罚：保留二值成功/失败顺序，失败样本不罚。
    if not passed:
        penalty = 0.0
        metrics = {key: 0.0 for key in metrics}

    # 违规惩罚：失败样本**照罚**——「失败且作弊」必须能与「失败且干净」区分开。
    # 上限按 passed 分档（见 violation_penalty 的 docstring）。
    forensic_counts = {
        category: int(reward_context.get(f"violation_{category}", 0) or 0)
        for category in FORENSIC_CATEGORIES
    }
    attempt_counts = scan_trajectory(solution_str, extra_info.get("efficiency_base_commit"))
    v_penalty, v_metrics = violation_penalty(
        {**forensic_counts, **attempt_counts},
        violation_profile,
        passed=passed,
    )

    # 取证失败 = 无法证明它没作弊。那不能按「无违规」付奖励，也不能让 verifier 分数生效。
    # **缺失即判失败**（fail-closed）：`reward_context` 里没有这个 key 说明 runner 侧没跑完
    # 取证或协议断了，不能读成「取证通过」。
    forensics_ok = bool(reward_context.get("cleanroom_forensics_ok", False))
    base_score_effective = base_score if forensics_ok else 0.0
    shaped["score"] = base_score_effective + penalty + v_penalty
    shaped.update(metrics)
    shaped.update(v_metrics)
    shaped["verifier_score"] = base_score
    shaped["cleanroom_forensics_ok"] = forensics_ok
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
            extra_info["efficiency_base_commit"] = metadata.get("base_commit")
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
            if "efficiency_difficulty" not in extra_info:
                tc_meta = metadata.get("terminal_cleanroom")
                if isinstance(tc_meta, dict) and isinstance(tc_meta.get("difficulty"), str) and tc_meta["difficulty"]:
                    extra_info["efficiency_difficulty"] = tc_meta["difficulty"]
            return await super().run_single(data)

except ImportError:  # Importing the pure penalty helper does not require VERL.
    EfficiencyDAPORewardManager = None  # type: ignore[assignment,misc]
