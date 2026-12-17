import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "efficiency_reward.py"
SPEC = importlib.util.spec_from_file_location("efficiency_reward", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_disabled_profile_has_no_effect():
    penalty, metrics = MODULE.efficiency_penalty(
        task_name="swe_rebench",
        token_count=100_000,
        num_turns=100,
        profile={"enabled": False},
    )
    assert penalty == 0
    assert metrics["efficiency_penalty"] == 0


def test_task_relative_joint_penalty_and_cap():
    penalty, metrics = MODULE.efficiency_penalty(
        task_name="swe_rebench",
        token_count=14_000,
        num_turns=16,
        behavior_counts={"duplicate_tool_calls": 2},
        profile={
            "enabled": True,
            "coefficient": 0.05,
            "gamma": 1,
            "C_max": 0.2,
            "tasks": {
                "swe_rebench": {
                    "q_length": 10_000,
                    "L_norm": 2_000,
                    "q_turns": 8,
                    "N_norm": 4,
                    "behavior": {"duplicate_tool_calls": 0.01},
                }
            },
        },
    )
    assert penalty == -0.2
    assert metrics["duplicate_tool_calls_count"] == 2


def test_no_penalty_below_task_baselines():
    penalty, _ = MODULE.efficiency_penalty(
        task_name="terminal_bench",
        token_count=2_000,
        num_turns=3,
        profile={
            "enabled": True,
            "tasks": {"terminal_bench": {"q_length": 4_000, "L_norm": 1_000, "q_turns": 5, "N_norm": 2}},
        },
    )
    assert penalty == 0


def test_unknown_task_profile_fails_closed():
    try:
        MODULE.efficiency_penalty(task_name="new_task", token_count=10, num_turns=1, profile={"enabled": True, "tasks": {}})
    except ValueError as exc:
        assert "no efficiency profile" in str(exc)
    else:
        raise AssertionError("missing task profile must be rejected")


def test_difficulty_specific_profile_takes_precedence():
    penalty, _ = MODULE.efficiency_penalty(
        task_name="swe_rebench",
        difficulty="50-200",
        token_count=12_000,
        num_turns=10,
        profile={
            "enabled": True,
            "tasks": {
                "swe_rebench": {"q_length": 10_000, "L_norm": 1_000, "q_turns": 8, "N_norm": 2},
                "swe_rebench:50-200": {"q_length": 11_000, "L_norm": 2_000, "q_turns": 9, "N_norm": 3},
            },
        },
    )
    assert penalty == -(0.05 * (1_000 / 2_000 + 1 / 3))


def test_cap_must_preserve_binary_success_ordering():
    try:
        MODULE.efficiency_penalty(
            task_name="swe_rebench",
            token_count=20_000,
            num_turns=20,
            profile={
                "enabled": True,
                "C_max": 1.0,
                "tasks": {"swe_rebench": {"q_length": 0, "L_norm": 1, "q_turns": 0, "N_norm": 1}},
            },
        )
    except ValueError as exc:
        assert "invalid efficiency profile" in str(exc)
    else:
        raise AssertionError("C_max >= 1 must be rejected")
