"""Live 8-GPU NCCL tests for 2x4 vs 1x8 checkpoint layout guard, continuous resume equivalence, & interleaved LOCAL_RANK consensus.

Hardened Gate-0 checks:
- Strict mode whitelist (unknown mode raises ValueError).
- Explicit `if not ...: raise RuntimeError` checks (never bypassed by `python -O`).
- Distinct per-parameter gradients for every Muon matrix so wrong owner mapping fails loudly.
- Full `param_groups`, `sharding_layout`, and exact key-set comparisons.
- Barrier before rank-0 prints final success marker.
"""
import os, sys
from pathlib import Path
import torch
import torch.distributed as dist

VALID_MODES = ("save_2x4", "load_2x4_on_1x8", "load_1x8_on_2x4", "interleaved_consensus")
mode = sys.argv[1]
if mode not in VALID_MODES:
    raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")
ckpt_dir = Path(sys.argv[2])
repo = sys.argv[3]
sys.path.insert(0, repo)

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
phys_local_rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", phys_local_rank)
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)


def _check(cond, msg):
    if not cond:
        raise RuntimeError(f"[rank {rank}] {msg}")


def _raw_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _compare_opt_dicts(a: dict, b: dict, ctx: str):
    _check(set(a.keys()) == set(b.keys()), f"{ctx}: top keys differ: {set(a.keys())} vs {set(b.keys())}")
    _check(a.get("sharding_layout") == b.get("sharding_layout"), f"{ctx}: sharding_layout differs")
    _check(a.get("param_groups") == b.get("param_groups"), f"{ctx}: param_groups differ")
    sa, sb = a["state"], b["state"]
    _check(set(sa.keys()) == set(sb.keys()), f"{ctx}: state PIDs differ")
    for pid in sa:
        _check(set(sa[pid].keys()) == set(sb[pid].keys()), f"{ctx}: pid {pid} keys differ")
        for k, va in sa[pid].items():
            vb = sb[pid][k]
            if torch.is_tensor(va):
                _check(torch.is_tensor(vb) and _raw_equal(va.cpu(), vb.cpu()), f"{ctx}: pid {pid} key {k} mismatch")
            else:
                _check(va == vb and type(va) is type(vb), f"{ctx}: pid {pid} key {k}: {va!r} != {vb!r}")


# Override LOCAL_WORLD_SIZE / LOCAL_RANK after device bind to test logical subgroup layouts on real 8-GPU NCCL.
if mode in ("save_2x4", "load_1x8_on_2x4"):
    os.environ["LOCAL_WORLD_SIZE"] = "4"
    os.environ["LOCAL_RANK"] = str(rank % 4)
elif mode == "load_2x4_on_1x8":
    os.environ["LOCAL_WORLD_SIZE"] = "8"
    os.environ["LOCAL_RANK"] = str(rank)
elif mode == "interleaved_consensus":
    os.environ["LOCAL_WORLD_SIZE"] = "4"
    os.environ["LOCAL_RANK"] = str(rank // 2)  # [0, 0, 1, 1, 2, 2, 3, 3]

from nexttransformer.training import sharded
from nexttransformer.training.sharded import ExperimentOptimizer, _intra_node_shard_info
sharded._LOCAL_GROUP_CACHE = None


def make_opt():
    torch.manual_seed(7)
    p_adam = torch.nn.Parameter(torch.randn(128, 64, device=device, dtype=torch.float32))
    p_muon = [torch.nn.Parameter(torch.randn(16, 16, device=device, dtype=torch.float32)) for _ in range(5)]
    groups = [
        dict(kind="adamw", params=[p_adam], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
        dict(kind="muon", params=p_muon, lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
    ]
    return ExperimentOptimizer(groups), p_adam, p_muon


def step_once(opt, p_adam, p_muon, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    p_adam.grad = torch.randn(p_adam.shape, device=device, dtype=p_adam.dtype, generator=g) * 0.1
    for idx, p in enumerate(p_muon):
        gi = torch.Generator(device=device).manual_seed(seed * 100 + idx)
        p.grad = torch.randn(p.shape, device=device, dtype=p.dtype, generator=gi) * (0.05 * (idx + 1))
    opt.step()
    torch.cuda.synchronize(device)


ckpt_dir.mkdir(parents=True, exist_ok=True)
ok_msg = ""
if mode == "save_2x4":
    opt, pa, pm = make_opt()
    pg, sr, sw = _intra_node_shard_info(world)
    _check(pg is not None and sr == rank % 4 and sw == 4, f"unexpected shard_info {(pg, sr, sw)}")
    step_once(opt, pa, pm, 101)
    sd = opt.state_dict()
    _check(sd.get("sharding_layout", {}).get("shard_world") == 4, f"bad layout {sd.get('sharding_layout')}")
    torch.save(
        {"opt": sd, "pa": pa.detach().cpu(), "pm": [p.detach().cpu() for p in pm]},
        ckpt_dir / f"ckpt_2x4_r{rank}.pt",
    )
    step_once(opt, pa, pm, 202)
    cont_pa = pa.detach().cpu()
    cont_pm = [p.detach().cpu() for p in pm]
    cont_opt = opt.state_dict()
    dist.barrier()

    opt2, pa2, pm2 = make_opt()
    saved = torch.load(ckpt_dir / f"ckpt_2x4_r{rank}.pt", map_location="cpu", weights_only=False)
    with torch.no_grad():
        pa2.copy_(saved["pa"].to(device))
        for p, s in zip(pm2, saved["pm"]):
            p.copy_(s.to(device))
    opt2.load_state_dict(saved["opt"])
    step_once(opt2, pa2, pm2, 202)

    _check(_raw_equal(pa2.detach().cpu(), cont_pa), "AdamW weight mismatch after 2x4 resume")
    for i, (p2, pc) in enumerate(zip(pm2, cont_pm)):
        _check(_raw_equal(p2.detach().cpu(), pc), f"Muon[{i}] weight mismatch after 2x4 resume")
    _compare_opt_dicts(opt2.state_dict(), cont_opt, "2x4_resume_vs_continuous")
    ok_msg = "NCCL_2X4_SAVE_AND_RESUME_BITWISE_EQ_CONTINUOUS_OK"

elif mode == "load_2x4_on_1x8":
    opt, pa, pm = make_opt()
    pg, sr, sw = _intra_node_shard_info(world)
    _check(pg is None and sr == rank and sw == 8, f"unexpected shard_info {(pg, sr, sw)}")
    saved = torch.load(ckpt_dir / f"ckpt_2x4_r{rank}.pt", map_location="cpu", weights_only=False)
    rejected = False
    try:
        opt.load_state_dict(saved["opt"])
    except ValueError as exc:
        _check("sharding layout" in str(exc), f"unexpected ValueError message: {exc}")
        _check(opt.state == {}, "opt.state was mutated on rejected load")
        rejected = True
    _check(rejected, "Expected ValueError for 2x4 -> 1x8!")
    step_once(opt, pa, pm, 101)
    sd_1x8 = opt.state_dict()
    _check("sharding_layout" not in sd_1x8, "1x8 checkpoint unexpectedly contains sharding_layout")
    torch.save(sd_1x8, ckpt_dir / f"ckpt_1x8_r{rank}.pt")
    ok_msg = "NCCL_2X4_ON_1X8_REJECTED_AND_1X8_SAVED_OK"

elif mode == "load_1x8_on_2x4":
    opt, _, _ = make_opt()
    pg, sr, sw = _intra_node_shard_info(world)
    _check(pg is not None and sr == rank % 4 and sw == 4, f"unexpected shard_info {(pg, sr, sw)}")
    sd_1x8 = torch.load(ckpt_dir / f"ckpt_1x8_r{rank}.pt", map_location="cpu", weights_only=False)
    rejected = False
    try:
        opt.load_state_dict(sd_1x8)
    except ValueError as exc:
        _check("sharding layout" in str(exc), f"unexpected ValueError message: {exc}")
        _check(opt.state == {}, "opt.state was mutated on rejected load")
        rejected = True
    _check(rejected, "Expected ValueError for 1x8 -> 2x4!")
    ok_msg = "NCCL_1X8_ON_2X4_REJECTED_OK"

elif mode == "interleaved_consensus":
    opt, pa, pm = make_opt()
    pg, sr, sw = _intra_node_shard_info(world)
    _check(pg is None and sr == rank and sw == 8, f"unexpected shard_info {(pg, sr, sw)}")
    step_once(opt, pa, pm, 101)
    ok_msg = "NCCL_INTERLEAVED_CONSENSUS_FALLBACK_OK"

dist.barrier()
if rank == 0:
    print(ok_msg, flush=True)
dist.barrier()
dist.destroy_process_group()
