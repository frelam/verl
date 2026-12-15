#!/usr/bin/env python3
"""校验推理冒烟 / 训练产物是否真的可用。

检查两类证据：
  1. --result-path：parallel_infer_verl 写出的 result.json（scored session 数、mean rm_score）。
  2. --log-dir：uni-agent 每个 session 的 trajectory.json + trajectory.npz
     （framework._write_trajectory_group），确认 finished / reward / 轮数 /
     token 级数组（prompt_ids / response_ids / response_mask）都真实存在。

任一硬性条件不满足即非 0 退出（fail-closed），避免「跑完了但其实全 0 分」被误判为打通。

用法：
  python scripts/05_check_run.py --result-path <result.json> --log-dir <log_dir> --expect-sessions 2
  python scripts/05_check_run.py --log-dir <train_agent_log_dir>          # 训练侧只汇总 session 产物
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HARD_FAILURES: list[str] = []
WARNINGS: list[str] = []


def fail(message: str) -> None:
    HARD_FAILURES.append(message)
    print(f"[check] FAIL: {message}", file=sys.stderr)


def warn(message: str) -> None:
    WARNINGS.append(message)
    print(f"[check] WARN: {message}")


def check_result(path: Path, expect_sessions: int | None) -> None:
    if not path.is_file():
        fail(f"result.json 不存在: {path}")
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    scored = int(payload.get("num_scored_sessions", 0))
    scores = payload.get("scores") or []
    print(
        f"[check] result.json: scored={scored} mean_rm_score={payload.get('mean_rm_score')} "
        f"prompts={payload.get('num_prompts')} n={payload.get('n')}"
    )
    if not scores:
        fail("result.json 里没有任何 score（rollout 可能全失败）")
    if expect_sessions is not None and scored < expect_sessions:
        fail(f"scored sessions {scored} < 期望 {expect_sessions}")


def _load_npz(path: Path) -> dict[str, Any] | None:
    try:
        import numpy as np
    except ImportError:  # noqa: BLE001
        warn("未安装 numpy，跳过 token 数组校验")
        return None
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def check_sessions(log_dir: Path, *, min_turns: int | None = None, min_turn_fraction: float = 0.0) -> None:
    if not log_dir.is_dir():
        fail(f"log_dir 不存在: {log_dir}")
        return

    session_dirs = sorted({p.parent for p in log_dir.rglob("trajectory.json")})
    if not session_dirs:
        fail(f"{log_dir} 下没有任何 trajectory.json（session 可能全部异常终止）")
        return

    finished_counter: Counter[str] = Counter()
    rewards: list[float] = []
    turns: list[int] = []
    model_tokens: list[int] = []
    missing_npz = 0
    bad_arrays = 0

    for session_dir in session_dirs:
        meta = json.loads((session_dir / "trajectory.json").read_text(encoding="utf-8"))
        trajectories = meta.get("trajectories") or []
        if not trajectories:
            fail(f"{session_dir}/trajectory.json 里没有 trajectory")
            continue

        npz_path = session_dir / "trajectory.npz"
        arrays = _load_npz(npz_path) if npz_path.is_file() else None
        if arrays is None:
            missing_npz += 1

        for index, traj in enumerate(trajectories):
            finished = traj.get("finished")
            finished_counter[str(finished)] += 1
            if traj.get("reward_score") is not None:
                rewards.append(float(traj["reward_score"]))
            if traj.get("num_turns") is not None:
                turns.append(int(traj["num_turns"]))
            model_token_count = int(traj.get("model_token_count") or 0)
            model_tokens.append(model_token_count)

            if arrays is None:
                continue
            prefix = f"traj{index}_"
            required = (f"{prefix}prompt_ids", f"{prefix}response_ids", f"{prefix}response_mask")
            if not all(key in arrays for key in required):
                bad_arrays += 1
                fail(f"{session_dir}/trajectory.npz 缺少 {required}")
                continue
            if len(arrays[f"{prefix}prompt_ids"]) == 0 or len(arrays[f"{prefix}response_ids"]) == 0:
                bad_arrays += 1
                fail(f"{session_dir}/trajectory.npz 的 prompt/response ids 为空")
            mask_sum = int(arrays[f"{prefix}response_mask"].sum())
            if mask_sum != model_token_count:
                bad_arrays += 1
                fail(
                    f"{session_dir} mask 求和 {mask_sum} != trajectory.json 的 model_token_count {model_token_count}"
                )

    print(f"[check] sessions={len(session_dirs)} finished={dict(finished_counter)}")
    if rewards:
        print(f"[check] reward: n={len(rewards)} mean={sum(rewards) / len(rewards):.4f} max={max(rewards):.4f}")
    if turns:
        print(f"[check] num_turns: mean={sum(turns) / len(turns):.1f} max={max(turns)}")
        if min_turns is not None:
            qualified = sum(turn >= min_turns for turn in turns)
            fraction = qualified / len(turns)
            print(f"[check] turns>={min_turns}: {qualified}/{len(turns)} ({fraction:.1%})")
            if max(turns) < min_turns:
                fail(f"没有 trajectory 达到 {min_turns} 轮，当前 max={max(turns)}")
            if fraction < min_turn_fraction:
                fail(
                    f"达到 {min_turns} 轮的比例 {fraction:.1%} < 要求 {min_turn_fraction:.1%}"
                )
    if model_tokens:
        print(f"[check] model_token_count: mean={sum(model_tokens) / len(model_tokens):.0f} max={max(model_tokens)}")

    if missing_npz:
        fail(f"{missing_npz} 个 session 缺少 trajectory.npz（没有 token 级轨迹就无法训练）")
    if model_tokens and max(model_tokens) == 0:
        fail("所有 trajectory 的 model_token_count 都是 0：没有任何可训练 token")
    if rewards and max(rewards) == 0.0:
        fail("所有 reward 都是 0：S2 验收要求 rm_scores 非全零（全 0 通常是 tool parser / verifier 配置问题）")
    if finished_counter.get("False", 0):
        fail(
            f"{finished_counter['False']} 个 trajectory finished=False（超时/预算耗尽/崩溃）："
            "S2 验收要求全部 finished=true"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result-path", default=None, help="parallel_infer_verl 的 --result-path")
    parser.add_argument("--log-dir", required=True, help="uni-agent session 日志根目录")
    parser.add_argument("--expect-sessions", type=int, default=None, help="期望的 scored session 数")
    parser.add_argument("--min-turns", type=int, default=None, help="pilot 门禁：至少一条 trajectory 达到该轮数")
    parser.add_argument(
        "--min-turn-fraction",
        type=float,
        default=0.0,
        help="pilot 门禁：达到 --min-turns 的 trajectory 最低比例（0 到 1）",
    )
    args = parser.parse_args()

    if not 0.0 <= args.min_turn_fraction <= 1.0:
        parser.error("--min-turn-fraction 必须在 [0, 1] 内")

    if args.result_path:
        check_result(Path(args.result_path), args.expect_sessions)
    check_sessions(
        Path(args.log_dir), min_turns=args.min_turns, min_turn_fraction=args.min_turn_fraction
    )

    if HARD_FAILURES:
        print(f"[check] 结果: FAILED（{len(HARD_FAILURES)} 项）", file=sys.stderr)
        return 1
    print(f"[check] 结果: PASS（{len(WARNINGS)} 条告警）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
