# stage8 — post-OPD post-training recipe (reasoning_rl + tool_rl)

`stage8` is the post-training stage that runs **after** the OPD distillation checkpoint
(`eval_ckpts/opd_merge_step160_*`, i.e. the model that finished OPD). It is a single mixed GRPO
run that trains the reasoning rows and the agentic tool-use rows together, with

* a re-balanced **data plan** (math topic boost, dataset "C"),
* a re-designed **reward** (loop-aware, order-preserving repetition handling),
* a specific **recipe** (24k responses, Ulysses SP=4, n=16, dual-clip, lr schedule, val suite),

and it is what produces the stage8 checkpoint series (`checkpoints_mixed_rl/mixed_rl_b_512_lr35/`).
"stage8" therefore names the *scheme*, not a single step: OPD (stage ≤7) → **stage8 (this)**.

```
OPD ckpt (step160) ──► stage8 mixed GRPO ──► stage8 ckpt series ──► (next stage)
                       ▲ data "C"          ▲ reward patch
                       ▲ recipe (this dir) ▲ verl code patches
```

Archive date 2026-12-07. Everything here lives on the shared dataset volume
(`/opt/huawei/dataset/lhy/...`) and survives `schedule-train` job restarts.

---

## 1. What changed vs the OPD-era baseline

| Area | Baseline (OPD phase B / early mixed) | stage8 | Where |
|---|---|---|---|
| Data mix | 49,186 rows, math 23.6%, geometry 19.2% of math | **56,938 rows, math 34.0%**, geo 29.7% / NT 20.8% / comb 12.9% of math | `data/DATA_STRATEGY.md` |
| Validation | AIME only, 60 prompts, n=1..4 | **180 prompts**: AIME24+25 (60), HumanEval (60), BFCL (60), n=4 | `data/DATA_STRATEGY.md` §4 |
| Reward | unbounded n-gram repetition penalty (a correct-but-looping answer could score −1, i.e. below a clean wrong answer) | **loop-aware fixed penalty + positive floor** (1.0 / 0.8 / 0.0 / −0.2 ordering) | the `compute_score.py` hunk in this patch, `opd_merge/reward_mixed.py` |
| Recipe | lr 3.5e-6, n=32, seq-mean-token-mean | **lr 1.75e-6 (halved at step 40), n=16, token-mean** | `stage8/recipe.md`, `recipe/patches/01-...` |
| Code | — | 7 patches to verl (validation dump, replay buffer, padding, llm_server retry, prime_code, metric_utils) | this patch (verl hunks) |
| Ops | — | guardian + LR-halving cron + resume-from-step machinery | `opd_merge/` (ops scripts) |

## 2. Contents (code + docs only)

```
README.md                     this file
DATA_STRATEGY.md              data plan: sources, mix table, val suite, how to rebuild
recipe.md                     hyperparameters, reward composition, ops schedule, rationale
results/VAL_RESULTS.md        val numbers through step 60, caveats included
data/builders/                build_math_boost.py, build_val_*.py, normalize_val_schema.py
baseline/                     exp2_env.sh snapshots the recipe hunks are relative to
opd_merge/ (parent dir)       exp2_env.sh, launch_mixed_rl.sh and the ops scripts
verl hunks                    the seven code changes, applied by this patch itself
```

**Not shipped on purpose:** the datasets, `mix_stats.json`, the val parquet files, the task-id leak
guards and the results CSVs. They are data artifacts on the shared dataset volume; regenerate them
with `data/builders/`. The mix table in `DATA_STRATEGY.md` and the numbers in
`results/VAL_RESULTS.md` record what the build produced.


## 3. Reproduce

Data is not in this patch: rebuild it first with `data/builders/` (see `DATA_STRATEGY.md` §5).


```bash
cd /opt/huawei/dataset/lhy/reasoning_RL

# code: apply the seven verl patches (paths are relative to reasoning_RL/ and tool_rl/)
#   01 -> reasoning_RL/verl        (git-tracked, `git apply`)
#   02..07 -> tool_rl/verl         (`patch -p1` inside tool_rl/verl)

# data: rebuild dataset C and the val set
python3 data/stage8/data/stage8/data/builders/build_math_boost.py --numina-dir <numina_hf/data>
python3 data/builders/build_val_aime.py && python3 data/builders/build_val_bench.py
python3 data/stage8/data/stage8/data/builders/normalize_val_schema.py          # unify extra_info for concatenation

# run
source opd_merge/exp2_env.sh
bash opd_merge/launch_mixed_rl.sh "$PPO_TOK"
```

The launch wrapper is `opd_merge/relaunch_exp2.sh` (what the guardian calls) and the guardian is
`opd_merge/watch_exp2.sh` + cron `exp2_guard_supervisor`.

## 4. Status at archive time (2026-12-07 16:00)

* Training resumed from `global_step_55` at 12:06 with the reward fix + `token-mean`; steps 56–60
  completed, step time 31–33 min, ckpt 60 saved, `RESUME_FROM` released.
* Val at step 60 (same 180 prompts, n=4) vs step 55: AIME 52.08% → **53.75%**, HumanEval
  93.75% → 95.00%, BFCL 90.0% → 90.0%, response length −6%.
* **Death-loop rate on AIME still rising** (11.7% at 55 → 17.1% at 60, 21.2% at an earlier-65
  draw). The reward fix is only 5 steps old at step 60; step 65 is the decision point
  (escalate `VERL_LOOP_PENALTY` 0.2 → 0.5 if it does not turn).
* Known unresolved: `loss_mask` KeyError under synthetic padding (mitigated, not root-caused);
  DAPO group filtering crashes the TransferQueue at refill (disabled, see `stage8/recipe.md` §7);
  checkpoint rotation had emptied `global_step_55` (restored from `best_so_far/`).

## 5. Naming

| Name | Meaning |
|---|---|
| OPD | on-policy distillation stage that produces the `opd_merge_step160_*` base model |
| **stage8** | this post-OPD post-training scheme: mixed reasoning + tool RL, data plan C, loop-aware reward, 24k/SP4/n16 recipe |
| dataset B / C | the pre-boost (49,186 rows) and stage8 (56,938 rows) training mixes |
| `mixed_rl_b_512_lr35` | the run name (historical: batch 512, lr 3.5e-6 before halving) |
