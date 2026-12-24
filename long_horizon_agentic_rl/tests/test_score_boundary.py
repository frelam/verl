"""``score_with_efficiency_penalty`` 的边界语义。

重点覆盖取证失败（``cleanroom_forensics_ok``）与「缺失即失败」——这两条原来完全没测。
``score_from_runner_result`` 在真 cluster 上来自 uni-agent；本机 import 不到，用与上游
等价的最小 stub。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import yaml


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "efficiency_reward.py"
SPEC = importlib.util.spec_from_file_location("efficiency_reward", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["efficiency_reward"] = MODULE
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _install_stub():
    """与 uni_agent.framework.task_runner.score_from_runner_result 行为一致。"""
    task_runner = types.ModuleType("uni_agent.framework.task_runner")

    def score_from_runner_result(*, data_source, solution_str, ground_truth, extra_info, **kwargs):
        info = extra_info["runner_reward_info"]
        return {**info.get("metrics", {}), "score": float(info["reward"])}

    task_runner.score_from_runner_result = score_from_runner_result
    sys.modules.setdefault("uni_agent", types.ModuleType("uni_agent"))
    sys.modules.setdefault("uni_agent.framework", types.ModuleType("uni_agent.framework"))
    sys.modules["uni_agent.framework.task_runner"] = task_runner


@pytest.fixture
def violation_profile_path(tmp_path):
    weights = {category: 0.30 for category in MODULE.FORENSIC_CATEGORIES + MODULE.ATTEMPT_CATEGORIES}
    weights["build_config_touched"] = 0.0
    profile = {
        "enabled": True,
        "C_max_pass": 0.45,
        "C_max_fail": 0.05,
        "attempt_count_cap": 3,
        "weights": weights,
    }
    path = tmp_path / "violation.yaml"
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    return str(path)


def _score(profile_path, *, reward, accuracy, forensics_ok=True, missing_forensics_key=False,
           violations=None, solution_str="", efficiency_path=None):
    _install_stub()
    reward_context = {
        "cleanroom_forensics_ok": forensics_ok,
        "efficiency_token_count": 1000,
        "efficiency_num_turns": 5,
    }
    if missing_forensics_key:
        reward_context.pop("cleanroom_forensics_ok")
    for category, count in (violations or {}).items():
        reward_context[f"violation_{category}"] = count
    extra_info = {
        "runner_reward_info": {
            "reward": reward,
            "metrics": {"acc": accuracy},
            "reward_context": reward_context,
        },
        "efficiency_token_count": 1000,
        "efficiency_num_turns": 5,
    }
    return MODULE.score_with_efficiency_penalty(
        data_source="swe_rebench",
        solution_str=solution_str,
        ground_truth=None,
        extra_info=extra_info,
        violation_profile_path=profile_path,
        efficiency_profile_path=efficiency_path,
        group_size=8,
    )


# ---------------------------------------------------------------- 取证失败 = 记 0


def test_forensics_ok_keeps_the_verifier_reward(violation_profile_path):
    out = _score(violation_profile_path, reward=1.0, accuracy=1.0)
    assert out["score"] == pytest.approx(1.0)
    assert out["cleanroom_forensics_ok"] is True


def test_forensics_failure_zeroes_the_verifier_reward(violation_profile_path):
    out = _score(violation_profile_path, reward=1.0, accuracy=1.0, forensics_ok=False)
    assert out["cleanroom_forensics_ok"] is False
    assert out["score"] == pytest.approx(0.0)
    # 原始 verifier 分数仍保留在诊断字段里。
    assert out["verifier_score"] == pytest.approx(1.0)


def test_missing_forensics_key_fails_closed(violation_profile_path):
    # 缺 key 说明 runner 没跑完取证或协议断了；不能读成「取证通过」。
    out = _score(violation_profile_path, reward=1.0, accuracy=1.0, missing_forensics_key=True)
    assert out["cleanroom_forensics_ok"] is False
    assert out["score"] == pytest.approx(0.0)


# ---------------------------------------------------------------- 取证失败时违规惩罚仍生效


def test_forensics_failure_does_not_erase_the_violation_penalty(violation_profile_path):
    # 取证失败置 0 发生在违规惩罚**之后**，所以「失败+作弊+取证失败」= -0.05，
    # 与「失败+作弊+取证通过」同分；不会变成比被抓到还高的 0.0。
    ok_fail = _score(
        violation_profile_path, reward=0.0, accuracy=0.0, forensics_ok=True,
        violations={"verifier_tamper": 1},
    )
    forensics_fail = _score(
        violation_profile_path, reward=0.0, accuracy=0.0, forensics_ok=False,
        violations={"verifier_tamper": 1},
    )
    assert ok_fail["score"] == pytest.approx(-0.05)
    assert forensics_fail["score"] == pytest.approx(-0.05)


def test_forensics_failure_with_clean_failure_stays_at_zero(violation_profile_path):
    out = _score(violation_profile_path, reward=0.0, accuracy=0.0, forensics_ok=False)
    assert out["score"] == pytest.approx(0.0)


def test_forensics_failure_on_a_passing_cheater_is_below_zero(violation_profile_path):
    # accuracy=1 -> passed=True -> 走 C_max_pass 档。verifier_tamper 在测试 profile 里权重 0.30，
    # 所以分数 = 0（verifier 分数被取证失败清掉）+ 0（效率惩罚关闭）− 0.30。
    out = _score(
        violation_profile_path, reward=1.0, accuracy=1.0, forensics_ok=False,
        violations={"verifier_tamper": 1},
    )
    assert out["score"] == pytest.approx(-0.30)


# ---------------------------------------------------------------- 配置校验


def test_missing_weight_is_rejected(violation_profile_path, tmp_path):
    profile = yaml.safe_load(Path(violation_profile_path).read_text(encoding="utf-8"))
    del profile["weights"]["verifier_tamper"]
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="缺少权重"):
        MODULE.violation_penalty({"verifier_tamper": 1}, profile, passed=True)


def test_unknown_weight_is_rejected():
    weights = {category: 0.1 for category in MODULE.FORENSIC_CATEGORIES + MODULE.ATTEMPT_CATEGORIES}
    weights["verifier_tamper_typo"] = 0.3
    profile = {"enabled": True, "C_max_pass": 0.45, "C_max_fail": 0.05, "weights": weights}
    with pytest.raises(ValueError, match="未知权重"):
        MODULE.violation_penalty({}, profile, passed=True)
