# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU (gloo) parity checks for MuonAdamW distributed modes (1D FSDP2 / 2D HSDP)."""

import copy
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from verl.utils.fsdp_optimizers import MuonAdamW


def _sharded_tensor(full, mesh, shard_dim):
    shard_world = mesh.size(shard_dim)
    process_group = mesh.get_group(shard_dim)
    shard_rank = dist.get_group_rank(process_group, dist.get_rank())
    rows = (full.shape[0] + shard_world - 1) // shard_world
    start = min(shard_rank * rows, full.shape[0])
    end = min(start + rows, full.shape[0])
    placements = tuple(Shard(0) if dim == shard_dim else Replicate() for dim in range(mesh.ndim))
    local = full[start:end].clone()
    return DTensor.from_local(
        local, mesh, placements, shape=full.shape, stride=full.stride(), run_check=False
    )


def _sharded_param(full, mesh, shard_dim):
    return torch.nn.Parameter(_sharded_tensor(full, mesh, shard_dim))


def _run_case(mesh, shard_dim, dtype, mode, bucket_max_elements):
    gen = torch.Generator().manual_seed(2026)
    specs = [((13, 7), 5), ((7, 13), 2), ((3, 4), 2), ((1, 4), 1), ((6, 5), 3)]
    # Scale down initial weights so small BF16 updates are visible in the comparison.
    full_matrices = [
        (torch.randn(shape, generator=gen) * 0.01).to(dtype) for shape, count in specs for _ in range(count)
    ]
    full_aux = [
        (torch.randn(11, generator=gen) * 0.01).to(dtype),
        (torch.randn(4, generator=gen) * 0.01).to(dtype),
    ]
    refs = [torch.nn.Parameter(t.detach().clone()) for t in full_matrices]
    ref_aux = [torch.nn.Parameter(t.detach().clone()) for t in full_aux]
    params = [_sharded_param(t, mesh, shard_dim) for t in full_matrices]
    aux_params = [_sharded_param(t, mesh, shard_dim) for t in full_aux]
    opt = MuonAdamW(
        [{"params": params, "use_muon": True}, {"params": aux_params, "use_muon": False}],
        lr=0.003,
        aux_lr=0.001,
        momentum=0.95,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        nesterov=True,
        ns_steps=5,
        ns_eps=1e-7,
        adjust_lr_fn="match_rms_adamw",
        distributed_mode=mode,
        bucket_max_elements=bucket_max_elements,
    )
    muon = torch.optim.Muon(
        refs,
        lr=0.003,
        weight_decay=0.01,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        eps=1e-7,
        adjust_lr_fn="match_rms_adamw",
    )
    adam = torch.optim.AdamW(
        ref_aux, lr=0.001, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8, foreach=False
    )
    # Sharded updates are applied from contiguous communication buffers while the
    # native reference may hand a transposed non-contiguous NS output to add_,
    # which can differ by one CPU rounding ulp; values remain numerically equal.
    if dtype == torch.float32:
        rtol, atol = 1e-5, 1e-7
    else:
        rtol, atol = 1e-2, 1e-5
    grad_gen = torch.Generator().manual_seed(777)
    for step in range(3):
        for full, p, r in zip(full_matrices, params, refs, strict=True):
            grad = torch.randn(full.shape, generator=grad_gen).to(dtype)
            r.grad = grad.clone()
            p.grad = _sharded_tensor(grad, mesh, shard_dim)
        for full, p, r in zip(full_aux, aux_params, ref_aux, strict=True):
            grad = torch.randn(full.shape, generator=grad_gen).to(dtype)
            r.grad = grad.clone()
            p.grad = _sharded_tensor(grad, mesh, shard_dim)
        opt.step()
        muon.step()
        adam.step()
        with torch.no_grad():
            for p, r in zip(params, refs, strict=True):
                torch.testing.assert_close(p.full_tensor(), r, rtol=rtol, atol=atol)
            for p, r in zip(aux_params, ref_aux, strict=True):
                torch.testing.assert_close(p.full_tensor(), r, rtol=rtol, atol=atol)
        if step == 1:
            state = copy.deepcopy(opt.state_dict())
            opt = MuonAdamW(
                [{"params": params, "use_muon": True}, {"params": aux_params, "use_muon": False}],
                lr=0.5,
                aux_lr=0.4,
                distributed_mode=mode,
                bucket_max_elements=bucket_max_elements,
            )
            opt.load_state_dict(state)


def _dist_worker(rank, world_size, port):
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        cases = [
            ("all_to_all", 64 * 1024 * 1024),
            ("all_to_all", 100),
            ("all_to_all", 50),
            ("owner", 64 * 1024 * 1024),
            ("replicated", 64 * 1024 * 1024),
        ]
        for dtype in (torch.float32, torch.bfloat16):
            for mode, bucket_max_elements in cases:
                _run_case(mesh, 0, dtype, mode, bucket_max_elements)
                dist.barrier()
    finally:
        dist.destroy_process_group()


def _hsdp_worker(rank, world_size, port):
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh = init_device_mesh("cpu", (world_size // 2, 2), mesh_dim_names=("ddp", "fsdp"))
        cases = [
            (torch.float32, "all_to_all", 64 * 1024 * 1024),
            (torch.float32, "all_to_all", 100),
            (torch.float32, "all_to_all", 50),
            (torch.float32, "owner", 64 * 1024 * 1024),
            (torch.float32, "replicated", 64 * 1024 * 1024),
            (torch.bfloat16, "all_to_all", 64 * 1024 * 1024),
        ]
        for dtype, mode, bucket_max_elements in cases:
            _run_case(mesh, 1, dtype, mode, bucket_max_elements)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo backend unavailable")
def test_distributed_modes_match_native():
    mp.spawn(_dist_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo backend unavailable")
def test_hsdp_2d_mesh_modes_match_native():
    mp.spawn(_hsdp_worker, args=(4, _free_port()), nprocs=4, join=True)
