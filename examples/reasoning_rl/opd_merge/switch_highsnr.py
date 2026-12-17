#!/usr/bin/env python3
"""Switch mixed_rl_bs512_n16 to the "higher-SNR" config at a given checkpoint.

Waits for the target global_step checkpoint to be saved, edits opd_merge/exp2_env.sh
(batch / n / lr / total steps), then TERMs the trainer so the guardian relaunches
with the new config from the newest checkpoint (same RUN_NAME, so monitor/evals
keep working and the resume needs no RESUME_FROM).

Example (defaults: from step 35, batch 512, n 32, mini 128, lr 1e-6):
    python3 opd_merge/switch_highsnr.py            # wait, edit, restart
    python3 opd_merge/switch_highsnr.py --dry-run  # just show what would change
"""
import argparse
import os
import re
import signal
import sys
import time

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
ENV = f"{ROOT}/opd_merge/exp2_env.sh"
RUN = "mixed_rl_bs512_n16"
CKPT = f"{ROOT}/checkpoints_mixed_rl/{RUN}"
DATA_ROWS = 18248


def log(msg):
    print(f"[switch] {time.strftime('%F %T')} {msg}", flush=True)


def trainer_pids(run=RUN):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            raw = open(f"/proc/{p}/cmdline", "rb").read().decode("utf-8", "ignore")
        except OSError:
            continue
        if "verl.trainer.main_ppo" in raw and run in raw:
            out.append(int(p))
    return out


def ckpt_ready(step):
    d = f"{CKPT}/global_step_{step}/actor"
    if not os.path.isdir(d):
        return False
    try:
        latest = int(open(f"{CKPT}/latest_checkpointed_iteration.txt").read().strip())
    except Exception:
        return False
    n_files = len([f for f in os.listdir(d) if f.endswith(".pt")])
    return latest >= step and n_files >= 40


def apply_env(batch, n, mini, lr, total_steps, beta1=None):
    text = open(ENV).read()
    orig = text
    def sub(pat, repl):
        nonlocal text
        new = re.sub(pat, repl, text, flags=re.M)
        if new == text:
            raise SystemExit(f"pattern not found: {pat}")
        text = new
    sub(r"^export TRAIN_BATCH_SIZE=.*$", f"export TRAIN_BATCH_SIZE={batch}")
    sub(r"^export ROLLOUT_N=.*$", f"export ROLLOUT_N={n}")
    sub(r"^export PPO_MINI_BATCH_SIZE=.*$", f"export PPO_MINI_BATCH_SIZE={mini}")
    sub(r"^export ACTOR_LR=.*$", f"export ACTOR_LR={lr}")
    sub(r"^export TOTAL_STEPS=.*$", f"export TOTAL_STEPS={total_steps}")
    if beta1 is not None:
        sub(r'^export OPTIM_BETAS=.*$', f'export OPTIM_BETAS="[{beta1},0.999]"')
    if text != orig:
        open(ENV, "w").write(text)
    log(f"exp2_env.sh updated: batch={batch} n={n} mini={mini} lr={lr} total_steps={total_steps}")
    for line in text.splitlines():
        if re.match(r"^export (TRAIN_BATCH_SIZE|PPO_MINI_BATCH_SIZE|ROLLOUT_N|ACTOR_LR|TOTAL_STEPS|OPTIM_BETAS|LOSS_AGG_MODE|ROLLOUT_TOP_P|LOGPROBS_MODE|LOAD_OPTIMIZER)=", line):
            log("  " + line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-step", type=int, default=35)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--mini", type=int, default=128)
    ap.add_argument("--lr", default="1e-6")
    ap.add_argument("--beta1", default=None, help="optional, e.g. 0.8")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="require the ckpt now instead of waiting")
    args = ap.parse_args()

    epoch_steps = (DATA_ROWS + args.batch - 1) // args.batch
    total = args.total_steps if args.total_steps is not None else args.from_step + epoch_steps
    if args.dry_run:
        log(f"DRY RUN: would switch at step {args.from_step} -> batch={args.batch} n={args.n} "
            f"mini={args.mini} lr={args.lr} total_steps={total}")
        text = open(ENV).read()
        for line in text.splitlines():
            if re.match(r"^export (TRAIN_BATCH_SIZE|PPO_MINI_BATCH_SIZE|ROLLOUT_N|ACTOR_LR|TOTAL_STEPS|OPTIM_BETAS)=", line):
                log("  current " + line)
        return

    log(f"waiting for {CKPT}/global_step_{args.from_step} ...")
    while True:
        if ckpt_ready(args.from_step):
            log(f"checkpoint global_step_{args.from_step} ready")
            break
        if args.no_wait:
            raise SystemExit(f"checkpoint global_step_{args.from_step} not ready (--no-wait)")
        time.sleep(60)

    apply_env(args.batch, args.n, args.mini, args.lr, total, args.beta1)

    pids = trainer_pids()
    log(f"TERM trainer pid(s) {pids}")
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError as e:
            log(f"kill {p}: {e}")
    for _ in range(60):
        time.sleep(2)
        if not trainer_pids():
            break
    time.sleep(180)  # guardian restart interval
    for _ in range(0, 240, 5):
        p = trainer_pids()
        if p:
            break
        time.sleep(5)
    pids = trainer_pids()
    log(f"new trainer pids: {pids}")
    for p in pids:
        try:
            raw = open(f"/proc/{p}/cmdline", "rb").read().decode("utf-8", "ignore")
            toks = [t for t in raw.split("\0") if any(k in t for k in
                    ("loss_agg_mode", "resume_from_path", "optim.lr", "optim.betas", "clip_ratio_low",
                     "clip_ratio_high", "rollout.n", "train_batch_size", "total_training_steps",
                     "rollout.top_p", "logprobs_mode", "load_contents"))]
            log("cmdline: " + " | ".join(toks))
        except OSError:
            pass
    log("done")


if __name__ == "__main__":
    main()
