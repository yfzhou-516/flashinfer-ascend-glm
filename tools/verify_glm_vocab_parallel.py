"""Check sharded cross entropy on two ranks and optionally MoE dispatch/combine on HCCL."""
import argparse
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flashinfer.glm_a5 import training as tr


def check_moe(rank):
    from flashinfer import glm_a5 as a5

    backend = dist.group.WORLD._get_backend(torch.device("npu"))
    comm = backend.get_hccl_comm_name(rank)
    x = torch.randn(32, 4096, generator=torch.Generator().manual_seed(54 + rank)).bfloat16()
    ids = torch.tensor([[0, 1], [1, 0]] * 16, dtype=torch.int32)
    scales = torch.tensor([[0.25, 0.75]] * 32)
    opts = dict(group_ep=comm, ep_world_size=2, ep_rank_id=rank, moe_expert_num=2)
    ids_npu = ids.npu()
    tokens, _, assist, counts, received, _, _ = a5.npu_moe_distribute_dispatch_v2(
        x.npu(), ids_npu, **opts,
    )
    assert counts.cpu().sum().item() == x.size(0) * 2
    result = a5.npu_moe_distribute_combine_v2(
        tokens * (rank + 1), ids_npu, assist, received, scales.npu(), **opts,
    )
    expected = x.float() * ((ids + 1) * scales).sum(-1, keepdim=True)
    torch.testing.assert_close(result.cpu().float(), expected, rtol=0.005, atol=1e-6)
    print("PASS MoE", rank)


def worker(rank, path, backend, moe):
    torch.set_num_threads(1)
    device = "cpu"
    if backend == "hccl":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
        device = f"npu:{rank}"
    dist.init_process_group(backend, rank=rank, world_size=2, init_method="file://" + path)
    try:
        if moe:
            check_moe(rank)
        torch.manual_seed(519)
        full = torch.randn(2, 6, 20, requires_grad=True)
        part = full.detach().chunk(2, -1)[rank].contiguous().to(device).requires_grad_()
        labels = torch.tensor([[0, 1, 5, 10, 13, 18], [19, -100, 9, 10, 7, 8]])
        for mode in ("none", "mean", "sum"):
            y = tr.vocab_parallel_cross_entropy(part, labels.to(device), reduction=mode)
            gold = tr.cross_entropy(full, labels, reduction=mode)
            torch.testing.assert_close(y.cpu(), gold)
            grad = torch.autograd.grad(y.sum(), part)[0]
            expected = torch.autograd.grad(gold.sum(), full)[0].chunk(2, -1)[rank]
            torch.testing.assert_close(grad.cpu(), expected)
            print("PASS", backend, rank, mode)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gloo", "hccl"], default="gloo")
    parser.add_argument("--moe", action="store_true", help="also check Ascend 950 MoE routing with HCCL")
    args = parser.parse_args()
    if args.moe and args.backend != "hccl":
        parser.error("--moe requires --backend hccl")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(os.path.join(tmp, "init"), args.backend, args.moe), nprocs=2, join=True)
