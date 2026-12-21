# Muon optimizer

Supported backends:

- **Megatron** (see below) — exposes Megatron-Core's `TensorParallelMuon`.
- **FSDP2** (experimental, see the section at the bottom) — native `torch.optim.Muon`
  Newton–Schulz, Muon on hidden 2D matrices + AdamW on embeddings/norms/biases,
  bucketed all-to-all for multi-node/multi-GPU (1D FSDP2 or 2D HSDP).

## Megatron backend

This PR exposes Megatron-Core's `TensorParallelMuon` (via `emerging_optimizers`)
in verl's native Megatron backend. Muon is applied to 2D weight matrices; all
other parameters (embeddings, norms, biases, router, lm_head) keep AdamW.

## How to enable

Add the following Hydra overrides to any Megatron GRPO/PPO run (e.g. one of the
scripts under `examples/grpo_trainer/*_megatron.sh`). Values below are the
recommended starting point and mirror the defaults documented in
`verl/trainer/config/optim/megatron.yaml`.

```bash
python3 -m verl.trainer.main_ppo \
    ... \
    actor_rollout_ref.actor.optim.optimizer=muon \
    actor_rollout_ref.actor.optim.use_layer_wise_distributed_optimizer=True \
    actor_rollout_ref.actor.optim.muon_momentum=0.95 \
    actor_rollout_ref.actor.optim.muon_nesterov=False \
    actor_rollout_ref.actor.optim.muon_split_qkv=True \
    actor_rollout_ref.actor.optim.muon_scale_mode=spectral \
    actor_rollout_ref.actor.optim.muon_coefficient_type=quintic \
    actor_rollout_ref.actor.optim.muon_num_ns_steps=5 \
    actor_rollout_ref.actor.optim.muon_tp_mode=blockwise \
    actor_rollout_ref.actor.optim.muon_match_adamw_update_rms=True
```

## Key knobs

| Field | Recommended | Meaning |
| --- | --- | --- |
| `optimizer` | `muon` | selects the Muon (emerging) optimizer; Muon on matrices, AdamW fallback on the rest. |
| `use_layer_wise_distributed_optimizer` | `True` | build Megatron's LayerWise distributed optimizer path so Muon's per-layer buffers are distributed (avoids the extra fp32 master clone; keeps memory below AdamW). |
| `muon_momentum` | `0.95` | Muon momentum; tuning it rarely helps. |
| `muon_nesterov` | `False` | Nesterov momentum for the Muon update. |
| `muon_split_qkv` | `True` | orthogonalize per-head QKV projections independently. |
| `muon_scale_mode` | `spectral` | update-scaling mode. |
| `muon_num_ns_steps` | `5` | Newton–Schulz iteration steps for the orthogonalization. |
| `muon_tp_mode` | `blockwise` | tensor-parallel sharding mode for the Muon update. |
| `muon_match_adamw_update_rms` | `True` | derive `muon_extra_scale_factor` from `betas[0]` so Muon's update RMS matches AdamW's — see below. |

A `muon_*` field that the installed Megatron-Core build does not declare raises at
build time instead of being silently ignored.

### Learning rate: Muon's effective step is `lr × muon_extra_scale_factor`

An AdamW learning rate is **not** directly reusable. Megatron-Core's default
`muon_extra_scale_factor = 1.0` is *not* AdamW-comparable: carrying an AdamW `lr`
over unchanged yields roughly a **4.4×** larger effective step (`1 / 0.2294`, see
below), which is a common cause of unstable or non-converging Muon runs.

`emerging_optimizers` gives the closed form for the factor that matches AdamW's
update RMS norm:

```
muon_extra_scale_factor = sqrt((1 - beta1) / (1 + beta1))
```

where `beta1` is AdamW's first-moment coefficient — `0.229416` at the default
`beta1 = 0.9` — quoted for orientation only. **Configure the switch, not the
number**: set `muon_match_adamw_update_rms=True` and verl derives the factor from
your `optim.betas[0]` and logs the resolved value on rank 0. A hand-entered
constant is the thing to avoid regardless of how it was obtained — anyone reading
the config can re-derive the switch's value from `beta1`, but not a pasted-in
literal. Setting both `muon_match_adamw_update_rms=True` and an explicit
`muon_extra_scale_factor` raises.

Note that `muon_scale_mode` and `muon_extra_scale_factor` are orthogonal and both
matter: the former normalizes for parameter *shape*, the latter for the
*momentum/EMA*. Sources: emerging_optimizers 0.3.0
`orthogonalized_optimizers/muon.py::get_muon_scale_factor` docstring,
<https://kexue.fm/archives/11267>, <https://arxiv.org/abs/2502.16982>. The often
quoted `0.2` is the value of the *factor* at `beta1 = 0.9`, not a target for any
measured update RMS.

## Notes

- Requires a Megatron-Core build with `emerging_optimizers` support.
- `use_layer_wise_distributed_optimizer=True` is what keeps Muon's peak optimizer
  memory below AdamW at 30B scale; without it the layer-wise buffers are not
  distributed.

## FSDP2 backend (experimental)

The native FSDP2 engine supports Muon via `verl/utils/fsdp_optimizers.py`
(`MuonAdamW`), which reuses PyTorch's native `torch.optim.Muon` Newton–Schulz math
(requires PyTorch >= 2.9 with `torch.optim.Muon`; verified against PyTorch 2.10.0
source and tested on 2.15.0 CPU). No extra dependency is needed. Hidden 2D matrices
(`q/k/v/o_proj`, `gate/up/down_proj`, ...) use Muon; embeddings, output/`v_head`
heads, norms and biases stay on AdamW. Works with 1D FSDP2 meshes and 2D HSDP
meshes (`fsdp_size` < world size, `(Replicate(), Shard(0))` placements).

```bash
python3 -m verl.trainer.main_ppo \
    ... \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.optimizer=MuonAdamW \
    actor_rollout_ref.actor.optim.optimizer_impl=verl.utils.fsdp_optimizers \
    actor_rollout_ref.actor.optim.lr=<muon_lr> \
    actor_rollout_ref.actor.optim.override_optimizer_config="{aux_lr: <adamw_lr>, distributed_mode: all_to_all}"
```

`override_optimizer_config` keys (see `MuonAdamW.__init__`):

| Field | Default | Meaning |
| --- | --- | --- |
| `aux_lr` | same as `lr` | LR for the AdamW group (embeddings/norms/biases) |
| `momentum` | `0.95` | Muon momentum |
| `nesterov` | `True` | Nesterov momentum |
| `ns_steps` | `5` | Newton–Schulz iterations |
| `adjust_lr_fn` | `match_rms_adamw` | LR scaling: `match_rms_adamw`, `original`, or null |
| `distributed_mode` | `all_to_all` | `all_to_all`: bucketed balanced shard exchange (default, recommended for multi-node/multi-GPU); `owner`: one rotating owner per matrix via gather+scatter (also automatic fallback for small buckets or a single matrix over budget); `replicated`: every rank runs NS on the full matrix |
| `bucket_max_elements` | `67108864` (64M BF16 elements ≈ 128 MiB per buffer) | Memory cap for one all-to-all chunk; lower it if temporary memory is tight, raise it for larger chunks/fewer collectives |

Notes:

- `all_to_all` groups Muon matrices by global shape and splits each shape bucket
  into chunks whose communication buffers stay within `bucket_max_elements`. In
  each chunk matrices are assigned round-robin to ranks in the shard subgroup; two
  equal-size `all_to_all_single` calls gather local row shards to their owners and
  scatter BF16 orthonormal updates back. Newton–Schulz runs once per matrix with
  balanced compute; per-rank traffic is about 2× its local shard volume and does
  not grow with world size. Peak temporary memory is about two communication
  buffers (≤ 2 × `bucket_max_elements` BF16 elements, ≈ 256 MiB at the default)
  plus one full-matrix NS scratch on the owner. Buckets with too few matrices
  (padding > 2×) or a single matrix larger than the budget fall back to `owner`.
- For multi-node training, either use a 1D mesh spanning nodes (`fsdp_size=-1`) or
  HSDP with `fsdp_size` set to the node-local GPU count. In the HSDP case each
  replica runs `all_to_all` only inside its own shard subgroup (typically
  intra-node), so optimizer communication stays off the cross-node link.
- `owner` keeps peak temporary memory to one full matrix and runs Newton–Schulz
  once per matrix, at the cost of a gather+scatter collective per Muon matrix per
  step. `replicated` is simpler but duplicates full-matrix NS compute and memory
  on every rank.
- Muon's effective step differs from AdamW: calibrate `lr` (Muon) and `aux_lr`
  (AdamW) separately; `match_rms_adamw` scales the update by `0.2*sqrt(max(rows, cols))`
  so AdamW-tuned LRs transfer approximately.
- `owner`/`all_to_all` require every Muon DTensor to have exactly one `Shard(0)`
  placement and `Replicate()` on any other mesh dimension (1D FSDP2 or 2D HSDP);
  other placements raise a clear error. All ranks must keep the same parameter
  group order and gradient presence.
- Works on FSDP2 row-sharded DTensors (including uneven/empty shards) with BF16/FP32
  compute, gradient clipping, LambdaLR scheduling, checkpointing and optimizer
  offload through the standard optimizer state interface. Only `strategy=fsdp2` is
  allowed; FSDP1 raises at optimizer build time.
- Numerical parity tests live in `tests/workers/test_fsdp_muon_on_cpu.py` (single
  process, exact vs native `torch.optim.Muon`/`AdamW`) and
  `tests/workers/test_fsdp_muon_distributed_cpu.py` (2-rank gloo 1D mesh and 4-rank
  gloo 2D HSDP mesh, including `state_dict`/`load_state_dict` resume). The original
  MirrorOPD-verl port was validated on CUDA; the new `all_to_all` and HSDP paths
  have only been exercised on CPU/gloo here. NPU (`torch_npu`) has not been
  verified yet — if NS matmuls or DTensor collectives misbehave there, try
  `distributed_mode=owner` or `replicated`, or fall back to AdamW.
