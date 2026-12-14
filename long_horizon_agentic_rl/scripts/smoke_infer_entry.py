#!/usr/bin/env python3
"""S2 推理冒烟入口：复用 uni-agent 的 parallel_infer_verl，只补一个 NPU 开关。

上游 `examples/inference/parallel_infer_verl.py::init_config` 用 hydra compose
`ppo_trainer`，而该配置里 `trainer.device` 默认是 `cuda`，脚本没有暴露覆盖入口。
推理路径的设备主要靠 verl 的平台自动探测，但显式设成 `npu` 更稳；这里用
「包一层 init_config」的方式补上，不改动 uni-agent 上游文件。

用法（其余参数原样透传给上游脚本）：
  SMOKE_DEVICE=npu python scripts/smoke_infer_entry.py \
      --data-path ... --model-path ... --task-config ... --tool-parser ...
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_upstream() -> ModuleType:
    root = Path(os.environ.get("UNI_AGENT_ROOT", ".")).expanduser().resolve()
    path = root / "examples" / "inference" / "parallel_infer_verl.py"
    if not path.is_file():
        raise SystemExit(f"[smoke] 找不到上游脚本: {path}（检查 UNI_AGENT_ROOT）")
    spec = importlib.util.spec_from_file_location("ua_parallel_infer_verl", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[smoke] 无法加载上游脚本: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = _load_upstream()
    device = os.environ.get("SMOKE_DEVICE", "").strip()
    if device:
        original_init_config = module.init_config

        def init_config(args, **kwargs):  # type: ignore[no-untyped-def]
            config = original_init_config(args, **kwargs)
            config.trainer.device = device
            print(f"[smoke] trainer.device 覆盖为 {device}")
            return config

        module.init_config = init_config
    module.main()


if __name__ == "__main__":
    main()
