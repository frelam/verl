# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Muon+AdamW with full-matrix Newton-Schulz under FSDP2.

Ported from MirrorOPD-verl (verl/utils/fsdp_optimizers.py) and extended with a
bucketed all-to-all mode for multi-node/multi-GPU efficiency. Uses the installed
PyTorch Muon Newton-Schulz implementation unchanged (torch >= 2.9; verified
against PyTorch 2.10.0). Muon applies to hidden 2D matrices; embeddings, output
heads, biases and norms use AdamW. Supports 1D FSDP2 meshes and 2D HSDP meshes
with ``(Replicate(), Shard(0))`` placements; collectives run on the shard-dimension
subgroup of the current rank.
"""

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

# Modules whose parameters must stay on AdamW even if they are 2D matrices
# (e.g. TRL value heads in critic models). Embeddings/heads are also excluded by
# identity through get_input_embeddings()/get_output_embeddings().
_HEAD_NAME_PARTS = {"lm_head", "v_head", "output_layer", "embed_out", "classifier", "score"}
_DISTRIBUTED_MODES = ("replicated", "owner", "all_to_all")


def _shard_mesh_dim(placements):
    """Return the mesh dim carrying Shard(0) when every other dim is Replicate."""
    shard_dim = None
    for i, placement in enumerate(placements):
        if isinstance(placement, Shard):
            if placement.dim != 0 or shard_dim is not None:
                return None
            shard_dim = i
        elif not isinstance(placement, Replicate):
            return None
    return shard_dim


def _shard_group_info(mesh, placements):
    shard_dim = _shard_mesh_dim(placements)
    if shard_dim is None:
        raise ValueError(
            "Muon distributed mode requires DTensor parameters with Shard(0) on one mesh dimension "
            "and Replicate on the others (1D FSDP2 or 2D HSDP)"
        )
    process_group = mesh.get_group(shard_dim)
    world = mesh.size(shard_dim)
    rank = dist.get_group_rank(process_group, dist.get_rank())
    return process_group, world, rank


def muon_parameter_groups(model):
    """Select hidden matrices structurally; tied embedding/head weights stay in AdamW.

    Custom architectures can instead supply explicit ``use_muon`` parameter groups
    directly to :class:`MuonAdamW`.
    """
    excluded = {
        id(p) for module in model.modules() if isinstance(module, torch.nn.Embedding) for p in module.parameters()
    }
    for accessor in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(model, accessor, None)
        if getter is not None:
            module = getter()
            if module is not None:
                excluded.update(id(p) for p in module.parameters())
    matrices, auxiliary = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            is_head = bool(set(name.split(".")) & _HEAD_NAME_PARTS)
            (matrices if p.ndim == 2 and id(p) not in excluded and not is_head else auxiliary).append(p)
    return [
        {"params": params, "use_muon": use_muon}
        for params, use_muon in ((matrices, True), (auxiliary, False))
        if params
    ]


class MuonAdamW(torch.optim.Optimizer):
    """Native-PyTorch Muon for explicit matrix groups, AdamW for auxiliary groups.

    Every group must specify ``use_muon``. All ranks must use identical group order
    and gradient presence, as required by the FSDP2 collective update path.

    ``distributed_mode``:

    - ``"all_to_all"`` (default): group matrices by global shape, split each shape
      bucket into chunks bounded by ``bucket_max_elements``, and assign a balanced
      rotating subset of full matrices to every rank in the shard subgroup. Two
      equal-size ``all_to_all_single`` calls per chunk gather local row shards to
      their owners and scatter orthonormal updates back; every rank then applies
      decay/update on its local shard. Per-rank traffic is about twice its local
      shard volume and does not grow with world size, Newton-Schulz runs exactly
      once per matrix with balanced load, and temporary buffers stay bounded by
      ``bucket_max_elements`` (BF16 elements per communication buffer). For 2D HSDP
      meshes the exchange happens inside each replica's shard subgroup. Recommended
      for multi-node / multi-GPU training.
    - ``"owner"``: one rotating owner per matrix, with a gather + NS + scatter per
      matrix. Used as fallback when a bucket is too small or a single matrix
      exceeds the memory budget.
    - ``"replicated"``: every rank gathers full matrices and runs NS redundantly.
    """

    def __init__(
        self,
        params,
        lr,
        aux_lr=None,
        momentum=0.95,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        nesterov=True,
        ns_steps=5,
        ns_eps=1e-7,
        adjust_lr_fn="match_rms_adamw",
        distributed_mode="all_to_all",
        bucket_max_elements=64 * 1024 * 1024,
    ):
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("MuonAdamW requires PyTorch with native torch.optim.Muon")
        if distributed_mode not in _DISTRIBUTED_MODES:
            raise ValueError(f"Muon distributed_mode must be one of {_DISTRIBUTED_MODES}")
        if not isinstance(bucket_max_elements, int) or bucket_max_elements <= 0:
            raise ValueError("bucket_max_elements must be a positive integer")
        try:
            from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, _adjust_lr, _zeropower_via_newtonschulz
        except ImportError as exc:
            raise RuntimeError(
                "MuonAdamW requires PyTorch >= 2.9 with torch.optim._muon internals "
                "(DEFAULT_A/B/C, _zeropower_via_newtonschulz, _adjust_lr)."
            ) from exc

        self.ns_coefficients = (DEFAULT_A, DEFAULT_B, DEFAULT_C)
        self.orthogonalize = _zeropower_via_newtonschulz
        self.adjust_lr = _adjust_lr
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_eps=ns_eps,
            adjust_lr_fn=adjust_lr_fn,
            distributed_mode=distributed_mode,
            bucket_max_elements=bucket_max_elements,
        )
        groups = list(params)
        for group in groups:
            if not isinstance(group, dict) or "use_muon" not in group:
                raise ValueError("MuonAdamW requires parameter groups with explicit use_muon")
            if not group["use_muon"] and aux_lr is not None:
                group.setdefault("lr", aux_lr)
        super().__init__(groups, defaults)
        self._bind_auxiliary()

    def add_param_group(self, param_group):
        group = dict(self.defaults, **param_group)
        if not isinstance(group.get("use_muon"), bool):
            raise ValueError("Each MuonAdamW parameter group must specify boolean use_muon")
        group["params"] = list(group["params"])
        if group["use_muon"]:
            # Validate against the same native implementation as the numerical oracle.
            torch.optim.Muon(
                [torch.nn.Parameter(torch.zeros(1, 1))],
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                momentum=group["momentum"],
                nesterov=group["nesterov"],
                ns_steps=group["ns_steps"],
                eps=group["ns_eps"],
                adjust_lr_fn=group["adjust_lr_fn"],
            )
            if group["distributed_mode"] not in _DISTRIBUTED_MODES:
                raise ValueError(f"Muon distributed_mode must be one of {_DISTRIBUTED_MODES}")
            if not isinstance(group["bucket_max_elements"], int) or group["bucket_max_elements"] <= 0:
                raise ValueError("bucket_max_elements must be a positive integer")
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError("Muon parameters must be 2D matrices")
                if (
                    group["distributed_mode"] in ("owner", "all_to_all")
                    and isinstance(p, DTensor)
                    and _shard_mesh_dim(p.placements) is None
                ):
                    raise ValueError(
                        f"{group['distributed_mode']} Muon requires DTensor parameters with Shard(0) on one "
                        "mesh dimension and Replicate on the others (1D FSDP2 or 2D HSDP)"
                    )
        else:
            torch.optim.AdamW([dict(group)], foreach=False)
        super().add_param_group(group)
        if hasattr(self, "auxiliary"):
            self._bind_auxiliary()

    def _bind_auxiliary(self):
        groups = [g for g in self.param_groups if not g["use_muon"]]
        self.auxiliary = torch.optim.AdamW(groups, foreach=False) if groups else None
        if self.auxiliary is not None:
            self.auxiliary.state = self.state

    @property
    def partition(self):
        result = {}
        for label, use_muon in (("muon", True), ("aux", False)):
            params = [p for g in self.param_groups if g["use_muon"] == use_muon for p in g["params"]]
            result[label + "_tensors"] = len(params)
            result[label + "_parameters"] = sum(p.numel() for p in params)
        return result

    def _muon_direction(self, p, group):
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p.grad)
        buffer = state["momentum_buffer"]
        buffer.lerp_(p.grad, 1 - group["momentum"])
        return p.grad.lerp(buffer, group["momentum"]) if group["nesterov"] else buffer

    def _orthogonalize_local(self, matrix, group):
        # torch 2.10 Newton-Schulz normalizes a bf16 input in place; clone so the
        # momentum buffer is never mutated.
        if matrix.dtype == torch.bfloat16:
            matrix = matrix.clone()
        return self.orthogonalize(matrix, self.ns_coefficients, group["ns_steps"], group["ns_eps"])

    def _apply_update(self, p, update, group):
        lr = group["lr"]
        adjusted_lr = self.adjust_lr(lr, group["adjust_lr_fn"], p.shape)
        if isinstance(p, DTensor):
            if not isinstance(update, DTensor):
                update = DTensor.from_local(
                    update.contiguous(),
                    p.device_mesh,
                    p.placements,
                    shape=p.shape,
                    stride=p.stride(),
                    run_check=False,
                )
            p.mul_(1 - lr * group["weight_decay"])
            p.add_(update, alpha=-adjusted_lr)
        else:
            p.mul_(1 - lr * group["weight_decay"])
            p.add_(update, alpha=-adjusted_lr)

    def _owner_orthogonalize(self, direction, group, index):
        """Gather to one rotating owner, run NS once, scatter BF16 update shards.

        Momentum stays sharded. Other ranks allocate only padded local shards;
        full matrices and Newton-Schulz intermediates exist only on the owner.
        Padding supports uneven and empty FSDP row shards. Collectives run on the
        Shard(0) mesh-dimension subgroup, so HSDP works within each replica.
        """
        mesh = direction.device_mesh
        placements = direction.placements
        process_group, world, _ = _shard_group_info(mesh, placements)
        local = direction.to_local()
        if world == 1:
            orthogonal = self._orthogonalize_local(local, group)
            return DTensor.from_local(
                orthogonal.contiguous(),
                mesh,
                placements,
                shape=direction.shape,
                stride=direction.stride(),
                run_check=False,
            )
        owner = dist.get_global_rank(process_group, index % world)
        is_owner = dist.get_rank() == owner
        rows = (direction.shape[0] + world - 1) // world
        # Native NS starts by casting to BF16: cast before communication to halve
        # gather traffic without changing the full-matrix numerical calculation.
        padded = torch.zeros((rows, direction.shape[1]), dtype=torch.bfloat16, device=local.device)
        padded[: local.shape[0]].copy_(local)
        full_buffer = padded.new_empty((rows * world, direction.shape[1])) if is_owner else None
        gathered = list(full_buffer.chunk(world, dim=0)) if is_owner else None
        dist.gather(padded, gather_list=gathered, dst=owner, group=process_group)
        chunks = None
        if is_owner:
            full = full_buffer[: direction.shape[0]]
            orthogonal = self.orthogonalize(full, self.ns_coefficients, group["ns_steps"], group["ns_eps"])
            if direction.shape[0] == rows * world:
                output = orthogonal.contiguous()
            else:
                output = orthogonal.new_zeros((rows * world, direction.shape[1]))
                output[: direction.shape[0]].copy_(orthogonal)
            chunks = list(output.chunk(world, dim=0))
        # Native Newton-Schulz produces BF16 updates on CPU and CUDA/NPU.
        update = torch.empty(padded.shape, dtype=torch.bfloat16, device=local.device)
        dist.scatter(update, scatter_list=chunks, src=owner, group=process_group)
        return DTensor.from_local(
            update[: local.shape[0]].contiguous(),
            mesh,
            placements,
            shape=direction.shape,
            stride=direction.stride(),
            run_check=False,
        )

    def _owner_fallback(self, params, group, cursor):
        for p in params:
            direction = self._muon_direction(p, group)
            orthogonal = self._owner_orthogonalize(direction, group, cursor)
            self._apply_update(p, orthogonal, group)
            cursor += 1
        return cursor

    def _all_to_all_chunk(self, params, group, mesh, cursor):
        """Exchange one shape chunk through two equal-size all_to_all_single calls.

        Every rank in the shard subgroup owns k slots (real or padded None). Rank
        s's k-th slot update is routed to its owner by block index; each rank
        computes Newton-Schulz for its owned matrices only, so compute is balanced
        across all ranks.
        """
        process_group, world, rank = _shard_group_info(mesh, params[0].placements)
        R, C = params[0].shape
        rp = (R + world - 1) // world
        elems = rp * C
        local_rows = max(0, min(rp, R - rank * rp))
        n = len(params)
        k = (n + world - 1) // world
        slots = world * k
        owned = [[] for _ in range(world)]
        for j in range(n):
            owned[(cursor + j) % world].append(j)
        cursor += n
        for r in range(world):
            owned[r].extend([None] * (k - len(owned[r])))
        placement = [None] * n
        for r in range(world):
            for t, j in enumerate(owned[r]):
                if j is not None:
                    placement[j] = (r, t)
        device = params[0].device
        send = torch.zeros(slots * elems, dtype=torch.bfloat16, device=device)
        for j, p in enumerate(params):
            if p.to_local().shape != (local_rows, C):
                raise RuntimeError("all_to_all Muon: unexpected DTensor local shard layout")
            direction = self._muon_direction(p, group)
            local = direction.to_local()
            r, t = placement[j]
            rows = local.shape[0]
            if rows:
                offset = (r * k + t) * elems
                send[offset : offset + rows * C].view(rows, C).copy_(local)
            del direction, local
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=process_group)
        del send
        # Reuse recv as the scatter-to-owner send buffer: slot (destination i, t)
        # is overwritten only after all source shards for slot t have been read.
        recv_v = recv.view(world, k, rp, C)
        for t, j in enumerate(owned[rank]):
            if j is None:
                continue
            full = torch.empty((R, C), dtype=torch.bfloat16, device=device)
            for s in range(world):
                rows_s = max(0, min(rp, R - s * rp))
                if rows_s:
                    full[s * rp : s * rp + rows_s].copy_(recv_v[s, t, :rows_s])
            ortho = self.orthogonalize(full, self.ns_coefficients, group["ns_steps"], group["ns_eps"])
            for i in range(world):
                rows_i = max(0, min(rp, R - i * rp))
                if rows_i:
                    recv_v[i, t, :rows_i].copy_(ortho[i * rp : i * rp + rows_i])
            del full, ortho
        del recv_v
        recv_back = torch.empty_like(recv)
        dist.all_to_all_single(recv_back, recv, group=process_group)
        del recv
        back_v = recv_back.view(world, k, rp, C)
        for j, p in enumerate(params):
            s, t = placement[j]
            self._apply_update(p, back_v[s, t, :local_rows], group)
        return cursor

    def _all_to_all_bucket(self, params, group, mesh, cursor):
        placements = params[0].placements
        shard_dim = _shard_mesh_dim(placements)
        if shard_dim is None:
            raise ValueError(
                "all_to_all Muon requires DTensor parameters with Shard(0) on one mesh dimension "
                "and Replicate on the others (1D FSDP2 or 2D HSDP)"
            )
        R, C = params[0].shape
        world = mesh.size(shard_dim)
        for p in params:
            if (
                not isinstance(p, DTensor)
                or p.device_mesh is not mesh
                or p.placements != placements
                or p.ndim != 2
                or tuple(p.shape) != (R, C)
            ):
                raise ValueError(
                    "all_to_all Muon requires 2D DTensors of one shape with matching Shard(0) placements on one mesh"
                )
        rp = (R + world - 1) // world
        elems = rp * C
        bucket_max = int(group["bucket_max_elements"])
        block_elems = world * elems
        if block_elems > bucket_max:
            # Budget cannot hold one padded block: fall back to per-matrix owner.
            return self._owner_fallback(params, group, cursor)
        max_params = max(world, (bucket_max // block_elems) * world)
        start = 0
        n_total = len(params)
        while start < n_total:
            n = min(max_params, n_total - start)
            chunk = params[start : start + n]
            slots = world * ((n + world - 1) // world)
            if slots > 2 * n:
                # Too few matrices to amortize the padding: per-matrix owner path.
                cursor = self._owner_fallback(chunk, group, cursor)
            else:
                cursor = self._all_to_all_chunk(chunk, group, mesh, cursor)
            start += n
        return cursor

    def _step_muon_group_legacy(self, group):
        index = -1
        for p in group["params"]:
            index += 1
            if p.grad is None:
                continue
            direction = self._muon_direction(p, group)
            if isinstance(direction, DTensor) and group["distributed_mode"] == "owner":
                orthogonal = self._owner_orthogonalize(direction, group, index)
            else:
                if isinstance(direction, DTensor):
                    full = direction.full_tensor()
                    orthogonal = self.orthogonalize(
                        full, self.ns_coefficients, group["ns_steps"], group["ns_eps"]
                    )
                    orthogonal = DTensor.from_local(
                        orthogonal, p.device_mesh, [Replicate()] * p.device_mesh.ndim, run_check=False
                    ).redistribute(placements=p.placements)
                else:
                    orthogonal = self._orthogonalize_local(direction, group)
            self._apply_update(p, orthogonal, group)

    def _step_muon_group_all_to_all(self, group):
        buckets = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if isinstance(p, DTensor):
                mesh = p.device_mesh
                placements_key = tuple((type(pl).__name__, getattr(pl, "dim", None)) for pl in p.placements)
            else:
                mesh = None
                placements_key = None
            key = (tuple(p.shape), id(mesh) if mesh is not None else None, placements_key)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = {"mesh": mesh, "params": []}
                buckets[key] = bucket
            bucket["params"].append(p)
        cursor = 0
        for bucket in buckets.values():
            mesh = bucket["mesh"]
            params = bucket["params"]
            if mesh is None:
                # Non-DTensor / single process: update local matrices directly.
                for p in params:
                    direction = self._muon_direction(p, group)
                    local = direction.to_local() if isinstance(direction, DTensor) else direction
                    orthogonal = self._orthogonalize_local(local, group)
                    self._apply_update(p, orthogonal, group)
                cursor += len(params)
                continue
            placements = params[0].placements
            shard_dim = _shard_mesh_dim(placements)
            if shard_dim is None:
                raise ValueError(
                    "all_to_all Muon requires DTensor parameters with Shard(0) on one mesh dimension "
                    "and Replicate on the others (1D FSDP2 or 2D HSDP)"
                )
            if mesh.size(shard_dim) == 1:
                for p in params:
                    direction = self._muon_direction(p, group)
                    local = direction.to_local()
                    orthogonal = self._orthogonalize_local(local, group)
                    self._apply_update(p, orthogonal, group)
                cursor += len(params)
                continue
            cursor = self._all_to_all_bucket(params, group, mesh, cursor)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if not group["use_muon"]:
                continue
            if group["distributed_mode"] == "all_to_all":
                self._step_muon_group_all_to_all(group)
            else:
                self._step_muon_group_legacy(group)
        if self.auxiliary is not None:
            self.auxiliary.step()
        return loss

    def load_state_dict(self, state_dict):
        result = super().load_state_dict(state_dict)
        for group in self.param_groups:
            if group.get("use_muon"):
                group.setdefault("distributed_mode", self.defaults["distributed_mode"])
                group.setdefault("bucket_max_elements", self.defaults["bucket_max_elements"])
        self._bind_auxiliary()
        return result
