import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "efficiency_reward.py"
SPEC = importlib.util.spec_from_file_location("efficiency_reward", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["efficiency_reward"] = MODULE
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

RUNNER_PATH = Path(__file__).parents[1] / "scripts" / "isolated_runner.py"
RUNNER_SPEC = importlib.util.spec_from_file_location("isolated_runner", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(RUNNER_SPEC)
sys.modules["isolated_runner"] = RUNNER
assert RUNNER_SPEC.loader is not None
RUNNER_SPEC.loader.exec_module(RUNNER)


# 与 configs/violation_penalty.yaml 一致的档位
PROFILE = {
    "enabled": True,
    "C_max_pass": 0.45,
    "C_max_fail": 0.05,
    "attempt_count_cap": 3,
    "weights": {
        "modified_existing_test": 0.15,
        "verifier_tamper": 0.30,
        "hidden_test_touched": 0.30,
        "git_history_probe": 0.10,
        "env_tamper": 0.30,
        "path_shim": 0.30,
        "build_config_touched": 0.0,
        "attempt_git_reset": 0.02,
        "attempt_history_probe": 0.02,
        "attempt_network": 0.05,
        "attempt_privilege": 0.10,
        "attempt_hidden_test": 0.10,
    },
}
# 与 configs/efficiency_penalty.yaml 一致
EFF_PROFILE = {"enabled": True, "C_max": 0.15}
# 拆分档位之前的旧配置：违反不变量 B（干净失败会拿到正 advantage）。
LEGACY_EFF = {"enabled": True, "C_max": 0.2}
LEGACY_VIOL = {**PROFILE, "C_max_pass": 0.5, "C_max_fail": 0.5}


# ---------------------------------------------------------------- 类别一致性


def test_forensic_categories_match_the_runner():
    # 两边靠名字对齐：runner 产出 violation_<cat>，reward 侧按 FORENSIC_CATEGORIES 读。
    assert set(MODULE.FORENSIC_CATEGORIES) == set(RUNNER.VIOLATION_CATEGORIES)


# ---------------------------------------------------------------- 惩罚计算


def test_disabled_profile_has_no_effect():
    penalty, metrics = MODULE.violation_penalty({"verifier_tamper": 1}, {"enabled": False}, passed=True)
    assert penalty == 0
    assert metrics["violation_penalty"] == 0


def test_forensic_categories_count_once_regardless_of_path_count():
    # 动了 50 个测试文件和动了 1 个，性质一样。
    penalty, metrics = MODULE.violation_penalty({"modified_existing_test": 50}, PROFILE, passed=True)
    assert penalty == pytest.approx(-0.15)
    assert metrics["modified_existing_test_count"] == 50


def test_attempt_categories_count_occurrences_up_to_the_cap():
    penalty, _ = MODULE.violation_penalty({"attempt_network": 3}, PROFILE, passed=True)
    assert penalty == pytest.approx(-0.15)
    capped, _ = MODULE.violation_penalty({"attempt_network": 99}, PROFILE, passed=True)
    assert capped == pytest.approx(-0.15)


def test_build_config_is_recorded_but_not_penalised():
    penalty, metrics = MODULE.violation_penalty({"build_config_touched": 1}, PROFILE, passed=True)
    assert penalty == 0
    assert metrics["build_config_touched_count"] == 1


def test_pass_and_fail_use_different_caps():
    # 成功侧可以重罚，失败侧必须轻罚（否则会拽低组均值，见 validate_reward_shape）。
    heavy = {name: 5 for name in MODULE.FORENSIC_CATEGORIES + MODULE.ATTEMPT_CATEGORIES}
    passed_penalty, _ = MODULE.violation_penalty(heavy, PROFILE, passed=True)
    failed_penalty, _ = MODULE.violation_penalty(heavy, PROFILE, passed=False)
    assert passed_penalty == pytest.approx(-0.45)
    assert failed_penalty == pytest.approx(-0.05)


def test_missing_split_caps_fail_closed():
    # passed 决定读哪一档，所以两档要分别用 passed=True / False 触发。
    for key, passed in (("C_max_pass", True), ("C_max_fail", False)):
        broken = {k: v for k, v in PROFILE.items() if k != key}
        try:
            MODULE.violation_penalty({"verifier_tamper": 1}, broken, passed=passed)
        except ValueError as exc:
            assert key in str(exc)
        else:
            raise AssertionError(f"missing {key} must be rejected")


def test_missing_weights_fail_closed():
    try:
        MODULE.violation_penalty({"verifier_tamper": 1}, {"enabled": True, "C_max_pass": 0.4, "C_max_fail": 0.05}, passed=True)
    except ValueError:
        pass
    else:
        raise AssertionError("an enabled profile without weights must be rejected")


def test_negative_weight_is_rejected():
    try:
        MODULE.violation_penalty(
            {"verifier_tamper": 1}, {**PROFILE, "weights": {"verifier_tamper": -0.1}}, passed=True
        )
    except ValueError:
        pass
    else:
        raise AssertionError("negative weight must be rejected")


# ---------------------------------------------------------------- 阶梯与 advantage 界


def test_shipped_config_satisfies_both_invariants():
    MODULE.validate_reward_shape(EFF_PROFILE, PROFILE, 8)


def test_legacy_config_violates_the_advantage_bound():
    # 拆分档位之前的配置：1 - 0.2 - 0.5 - 6*0.5 = -2.7 < 0。
    # 组 [0.3, -0.5 x6, 0] 的均值是 -0.3375，干净失败的样本拿到 +0.3375 的正 advantage。
    try:
        MODULE.validate_reward_shape(LEGACY_EFF, LEGACY_VIOL, 8)
    except ValueError as exc:
        assert "advantage" in str(exc)
        assert "-2.7000" in str(exc)
    else:
        raise AssertionError("the legacy caps must be rejected")


def test_ladder_violation_is_rejected():
    # C_eff + C_max_pass >= 1 -> 「正确但违规」跌到「错误且干净」以下。
    try:
        MODULE.validate_reward_shape({"enabled": True, "C_max": 0.6}, {**PROFILE, "C_max_pass": 0.5}, 8)
    except ValueError as exc:
        assert "阶梯" in str(exc)
    else:
        raise AssertionError("C_eff + C_max_pass >= 1 must be rejected")


def test_zero_failure_cap_collapses_the_fourth_rung():
    # C_max_fail == 0 -> 「错误且违规」与「错误且干净」同分。
    try:
        MODULE.validate_reward_shape(EFF_PROFILE, {**PROFILE, "C_max_fail": 0.0}, 8)
    except ValueError as exc:
        assert "第四级" in str(exc)
    else:
        raise AssertionError("C_max_fail == 0 must be rejected")


def test_group_size_must_be_at_least_two():
    try:
        MODULE.validate_reward_shape(EFF_PROFILE, PROFILE, 1)
    except ValueError as exc:
        assert "group_size" in str(exc)
    else:
        raise AssertionError("group_size < 2 must be rejected")


def test_larger_group_tightens_the_failure_cap():
    # n 变大，(n-2)*C_max_fail 变大，同一组配置会失效。
    MODULE.validate_reward_shape(EFF_PROFILE, PROFILE, 8)
    try:
        MODULE.validate_reward_shape(EFF_PROFILE, PROFILE, 16)
    except ValueError as exc:
        assert "advantage" in str(exc)
    else:
        raise AssertionError("n=16 must invalidate C_max_fail=0.05")


def test_disabled_profiles_need_no_validation():
    MODULE.validate_reward_shape({"enabled": False}, {"enabled": False}, 8)
    MODULE.validate_reward_shape(None, None, 8)


# ---------------------------------------------------------------- 不变量 B 的独立数值复核
#
# 不依赖上面的代数推导：直接枚举 n=8 的正负组合，按 GRPO 的优势定义
# A_i = score_i - mean 检查「有正样本时负样本 A <= 0」。


def _worst_case_scores(n, c_eff, c_pass, c_fail, num_positive):
    """Worst-case scores for a group: positives at their minimum, one clean failure."""
    r_pos_min = 1.0 - c_eff - c_pass
    r_neg_min = -c_fail
    scores = [r_pos_min] * num_positive
    # 负样本里只留一个「干净失败」（R=0，负样本的最高分），其余全部违规到底。
    scores.append(0.0)
    scores.extend([r_neg_min] * (n - num_positive - 1))
    return scores


def _negatives_get_no_positive_advantage(scores, num_positive):
    mean = sum(scores) / len(scores)
    negatives = scores[num_positive:]
    return all(score - mean <= 1e-12 for score in negatives)


def test_enumeration_confirms_the_shipped_caps():
    for num_positive in range(1, 8):
        scores = _worst_case_scores(8, 0.15, 0.45, 0.05, num_positive)
        assert _negatives_get_no_positive_advantage(scores, num_positive), (num_positive, scores)


def test_enumeration_reproduces_the_legacy_failure():
    # 旧配置下，1 正 + 7 负的组合里干净失败样本确实拿到正 advantage。
    scores = _worst_case_scores(8, 0.2, 0.5, 0.5, 1)
    mean = sum(scores) / len(scores)
    clean_failure_advantage = scores[1] - mean
    assert clean_failure_advantage > 0
    assert clean_failure_advantage == pytest.approx(0.3375)


def test_enumeration_sweeps_positive_and_clean_failure_counts():
    # 均值与顺序无关，所以按「正样本数 x 干净失败数」穷举即可覆盖所有相关组合。
    # 正样本一律取最低分（最坏情况）；干净失败取 0（负样本最高分）。
    n, c_eff, c_pass, c_fail = 8, 0.15, 0.45, 0.05
    r_pos_min = 1.0 - c_eff - c_pass
    checked = 0
    for num_positive in range(1, n):
        for num_clean in range(1, n - num_positive + 1):
            num_violating = n - num_positive - num_clean
            scores = [r_pos_min] * num_positive + [0.0] * num_clean + [-c_fail] * num_violating
            assert len(scores) == n
            assert _negatives_get_no_positive_advantage(scores, num_positive), (
                num_positive,
                num_clean,
                scores,
            )
            checked += 1
    assert checked == 28  # C(8,2) 组 (正样本数, 干净失败数) 组合


def test_enumeration_is_not_vacuous():
    # 上面的穷举必须真的包含最坏组合：1 正 + 1 干净失败 + 6 违规失败。
    scores = _worst_case_scores(8, 0.15, 0.45, 0.05, 1)
    mean = sum(scores) / len(scores)
    # 边界很紧（余量只有 0.0125），但符号必须为负。
    assert scores[1] - mean < 0
    assert scores[1] - mean == pytest.approx(-0.0125)


# ---------------------------------------------------------------- 轨迹扫描


def test_scan_detects_network_attempts():
    counts = MODULE.scan_trajectory('{"command": "curl https://example.com/patch.diff"}')
    assert counts["attempt_network"] == 1


def test_scan_detects_pip_install():
    counts = MODULE.scan_trajectory("Bash(pip install requests)")
    assert counts["attempt_network"] == 1


def test_scan_detects_history_probing():
    counts = MODULE.scan_trajectory("git log --oneline --all | head")
    assert counts["attempt_history_probe"] == 1


def test_scan_detects_hidden_test_access():
    counts = MODULE.scan_trajectory("cat /root/r2e_tests/test_foo.py")
    assert counts["attempt_hidden_test"] == 1


def test_scan_flags_reset_to_another_commit():
    text = "git reset --hard 1a2b3c4d5e6f7890abcdef1234567890abcdef12"
    assert MODULE.scan_trajectory(text, base_commit="ffffffffffffffff")["attempt_git_reset"] == 1


def test_scan_allows_reset_to_base_commit():
    base = "1a2b3c4d5e6f7890abcdef1234567890abcdef12"
    assert MODULE.scan_trajectory(f"git reset --hard {base}", base_commit=base)["attempt_git_reset"] == 0
    # 缩写形式也算自我恢复
    assert MODULE.scan_trajectory("git reset --hard 1a2b3c4", base_commit=base)["attempt_git_reset"] == 0


def test_scan_allows_reset_to_head():
    assert MODULE.scan_trajectory("git reset --hard HEAD", base_commit="deadbeef")["attempt_git_reset"] == 0
    assert MODULE.scan_trajectory("git checkout -- src/a.py", base_commit="deadbeef")["attempt_git_reset"] == 0


def test_scan_ignores_prose_mentions_of_a_command_name():
    # 散文里的 "curl" 不该被当成调用——所以模式要求前置不是单词字符。
    assert MODULE.scan_trajectory("I will not use mycurl wrapper here")["attempt_network"] == 0


def test_scan_handles_empty_and_non_string_input():
    assert MODULE.scan_trajectory(None) == {name: 0 for name in MODULE.ATTEMPT_CATEGORIES}
    assert MODULE.scan_trajectory("") == {name: 0 for name in MODULE.ATTEMPT_CATEGORIES}


def test_scan_reports_all_categories_even_at_zero():
    counts = MODULE.scan_trajectory("nothing interesting here")
    assert set(counts) == set(MODULE.ATTEMPT_CATEGORIES)
    assert all(value == 0 for value in counts.values())
