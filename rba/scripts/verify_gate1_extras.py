"""Gate-1 live multi-GPU NCCL verification tests:
1. `nonpow2_ddp`: 3-rank NCCL DDP comparing `train._wrap_ddp` vs upstream default DDP on BF16 `[5, 0, 0]` & multi-layer BF16 model.
2. `dist_nonfinite`: 8-rank real `train.main()` NCCL DDP run injecting NaN on ONLY rank 0 during step 1 backward,
   proving real DDP AllReduce propagates NaN to all 8 ranks and `train.main()` raises BEFORE `optimizer.step()`
   mutates weights or optimizer moments on ANY rank.
3. `expert_save` / `expert_resume`: real multi-replica ExpertOptimizer checkpoint save -> BRAND-NEW process restart ->
   step 2 matching continuous 2-step run raw-byte identically across 3 cases:
   - 2 replicas, 12 matrices (`[6, 6]`, exact divisible)
   - 4 replicas, 15 matrices (`[4, 4, 4, 3]`, non-empty short tail)
   - 4 replicas, 6 matrices (`[2, 2, 2, 0]`, empty last owner)
"""
import json, os, sys
from dataclasses import replace
from pathlib import Path
import torch
import torch.distributed as dist

VALID_MODES = ("nonpow2_ddp", "dist_nonfinite", "expert_save", "expert_resume")
mode = sys.argv[1]
if mode not in VALID_MODES:
    raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")
work_dir = Path(sys.argv[2])
repo = sys.argv[3]
sys.path.insert(0, repo)

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", local_rank)


def _check(cond, msg):
    if not cond:
        raise RuntimeError(f"[rank {rank}] {msg}")


def _raw_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


if mode == "dist_nonfinite":
    # Let `train.main()` initialize and manage the real 8-rank NCCL process group & DDP loop itself!
    _check(world == 8, f"dist_nonfinite expects world=8, got {world}")
    from nexttransformer import train as train_mod
    from nexttransformer.models.config import debug_config

    class FakeTok:
        def get_vocab_size(self): return 64

    class FakeStream:
        vocab, length = 64, 12
        def __init__(self, data_dir, tokenizer, split, rank=0, world=1, sequence_len=12):
            self.rank, self.length, self.rows = rank, sequence_len, 0
        def batch(self, size, dev):
            out = []
            for row in range(self.rows, self.rows + size):
                g = torch.Generator().manual_seed(1_000_003 * self.rank + row)
                out.append(torch.randint(self.vocab, (self.length + 1,), generator=g))
            self.rows += size
            toks = torch.stack(out).to(dev)
            return toks[:, :-1], toks[:, 1:]
        def state_dict(self): return dict(rows=self.rows)
        def load_state_dict(self, state): self.rows = state["rows"]

    config = replace(debug_config("mha_no_ve"), vocab_size=64)
    proof = dict(formula_version="test", flops_per_token=1e9, total_training_flops=1,
                 stages=[dict(stage="joint", depth=None, cost=dict(total=5e15, phases=dict(forward=2e15)))])
    train_mod.admit_config = lambda path: (config, proof)
    train_mod.review_config = lambda path: (config, proof, [])
    train_mod.verify_resources = lambda resources, data_dir: (dict(tokenizer_sha256="t"), "manifest")
    train_mod.RustBPETokenizer.from_directory = staticmethod(lambda path: FakeTok())
    train_mod.BestFitStream = FakeStream
    train_mod.evaluate_bpb = lambda *a, **kw: dict(bpb=1.0, input_tokens=kw["tokens"], split=kw["split"], seconds=0.0, smoke=True)
    train_mod.evaluate_core = lambda *a, **kw: dict(core_metric=0.0, results={}, full_core=False)

    captured = {"steps": 0}
    orig_build_opt = train_mod.build_optimizer

    def tracking_build_opt(model, tc):
        opt = orig_build_opt(model, tc)
        captured["model"] = model
        captured["opt"] = opt
        orig_step = opt.step

        def guarded_step():
            captured["steps"] += 1
            return orig_step()

        opt.step = guarded_step
        first_param = next(p for p in model.parameters() if p.requires_grad)
        seen_bwd = [0]

        def inject_nan_rank0_only(grad):
            seen_bwd[0] += 1
            # bwd 1 = warm_up, bwd 2 = step 0 (valid), bwd 3 = step 1 -> inject NaN on rank 0 ONLY!
            if seen_bwd[0] == 3:
                captured["w_before"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                captured["o_before"] = {
                    pid: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                    for pid, st in opt.state_dict()["state"].items()
                }
                captured["steps_before"] = captured["steps"]
                if rank == 0:
                    return torch.full_like(grad, float("nan"))
            return grad

        first_param.register_hook(inject_nan_rank0_only)
        return opt

    train_mod.build_optimizer = tracking_build_opt
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = work_dir / "cfg.json"
    if rank == 0:
        cfg_p.write_text(json.dumps(dict(calibration=dict(dense_flops_per_token=4.6e9))))
    # Wait briefly for rank 0 to write cfg.json before train.main initializes PG
    import time
    for _ in range(100):
        if cfg_p.exists():
            break
        time.sleep(0.05)

    raised = False
    try:
        train_mod.main([
            "--config", str(cfg_p), "--output", str(work_dir / "out"),
            "--runtime-dir", str(work_dir / "rt"), "--resources", str(work_dir / "res"),
            "--data-dir", str(work_dir / "data"), "--micro-batch", "2",
            "--smoke-steps", "3", "--smoke-accumulation", "1",
            "--rolling-every", "10", "--log-every", "1", "--wandb-mode", "disabled",
        ])
    except RuntimeError as exc:
        _check("non-finite" in str(exc), f"unexpected error: {exc}")
        raised = True

    _check(raised, "real 8-GPU train.main() did not raise RuntimeError on rank-0 NaN!")
    _check(captured["steps"] == captured["steps_before"] == 1, f"optimizer.step ran on NaN step: {captured['steps']} vs {captured['steps_before']}")
    for k, before in captured["w_before"].items():
        _check(_raw_equal(captured["model"].state_dict()[k].cpu(), before), f"weight {k} mutated on NaN!")
    o_after = captured["opt"].state_dict()["state"]
    _check(set(o_after) == set(captured["o_before"]), "opt state PIDs changed on NaN!")
    for pid, st_b in captured["o_before"].items():
        for k, vb in st_b.items():
            va = o_after[pid][k]
            if torch.is_tensor(vb):
                _check(_raw_equal(va.cpu(), vb), f"opt[{pid}][{k}] mutated on NaN!")
            else:
                _check(va == vb, f"opt[{pid}][{k}] mutated: {va} != {vb}")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print("GATE1_REAL_TRAIN_8GPU_RANK0_NAN_ZERO_MUTATION_OK", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    sys.exit(0)

# Modes below manage their own NCCL process group directly
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)

if mode == "nonpow2_ddp":
    _check(world == 3, f"nonpow2_ddp expects world=3, got {world}")
    from nexttransformer import train as train_mod
    from torch.nn.parallel import DistributedDataParallel as DDP

    class TinyBF16(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.ones(64, 64, device=device, dtype=torch.bfloat16))
            self.w2 = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 64 * 64, device=device, dtype=torch.bfloat16).view(64, 64))

        def forward(self, x):
            return (x @ self.w1 @ self.w2).float().sum()

    m_ref = TinyBF16()
    m_pr = TinyBF16()
    with torch.no_grad():
        m_pr.w1.copy_(m_ref.w1)
        m_pr.w2.copy_(m_ref.w2)
    ddp_ref = DDP(m_ref, device_ids=[device.index], broadcast_buffers=False)
    ddp_pr = train_mod._wrap_ddp(m_pr, device, world)

    # Specifically include the [5, 0, 0] BF16 counterexample where NCCL AVG differs from PyTorch DDP!
    x = torch.full((4, 64), 5.0 if rank == 0 else 0.0, device=device, dtype=torch.bfloat16)
    ddp_ref(x).backward()
    ddp_pr(x).backward()
    torch.cuda.synchronize(device)
    _check(_raw_equal(m_ref.w1.grad.cpu(), m_pr.w1.grad.cpu()), "world=3 w1.grad raw-byte mismatch!")
    _check(_raw_equal(m_ref.w2.grad.cpu(), m_pr.w2.grad.cpu()), "world=3 w2.grad raw-byte mismatch!")
    dist.barrier()
    if rank == 0:
        print("GATE1_NONPOW2_WORLD3_DDP_RAW_EQUAL_OK", flush=True)

elif mode in ("expert_save", "expert_resume"):
    _check(world == 8, f"{mode} expects world=8, got {world}")
    from nexttransformer.scaling.expert_optimizer import ExpertOptimizer

    # Cover all 3 ownership shapes:
    # (2, 3, 4) -> 12/2 = [6, 6] (divisible)
    # (4, 3, 5) -> 15/4 = [4, 4, 4, 3] (non-empty short tail)
    # (4, 3, 2) ->  6/4 = [2, 2, 2, 0] (empty last owner)
    work_dir.mkdir(parents=True, exist_ok=True)
    for case_idx, (n_rep, banks_n, local_e) in enumerate([(2, 3, 4), (4, 3, 5), (4, 3, 2)]):
        my_rep_pg = None
        for g_idx in range(world // n_rep):
            pg = dist.new_group(ranks=list(range(g_idx * n_rep, (g_idx + 1) * n_rep)))
            if rank // n_rep == g_idx:
                my_rep_pg = pg
        torch.manual_seed(42 + case_idx)
        p_rep = torch.nn.Parameter(torch.randn(128, 64, device=device, dtype=torch.float32))
        banks = [torch.nn.Parameter(torch.randn(local_e, 6, 10, device=device, dtype=torch.float32)) for _ in range(banks_n)]
        groups = [
            dict(kind="adamw", params=[p_rep], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind="muon", expert=True, params=banks, lr=0.02, initial_lr=0.02,
                 momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.1, initial_weight_decay=0.1),
        ]
        opt = ExpertOptimizer(groups, replica_group=my_rep_pg)

        def _set_grads(step_seed):
            g0 = torch.Generator(device=device).manual_seed(step_seed)
            p_rep.grad = torch.randn(p_rep.shape, device=device, generator=g0) * 0.1
            for bi, b in enumerate(banks):
                gb = torch.Generator(device=device).manual_seed(step_seed * 100 + bi)
                b.grad = torch.randn(b.shape, device=device, generator=gb) * (0.05 * (bi + 1))

        tag = f"case{case_idx}_rep{n_rep}_tot{banks_n*local_e}_r{rank}"
        if mode == "expert_save":
            _set_grads(1001)
            opt.step()
            torch.cuda.synchronize(device)
            torch.save(
                {"p_rep": p_rep.detach().cpu(), "banks": [b.detach().cpu() for b in banks], "opt": opt.state_dict()},
                work_dir / f"{tag}_step1.pt",
            )
            _set_grads(2002)
            opt.step()
            torch.cuda.synchronize(device)
            torch.save(
                {"p_rep": p_rep.detach().cpu(), "banks": [b.detach().cpu() for b in banks], "opt": opt.state_dict()},
                work_dir / f"{tag}_cont2.pt",
            )
        else:
            s1 = torch.load(work_dir / f"{tag}_step1.pt", map_location="cpu", weights_only=False)
            cont2 = torch.load(work_dir / f"{tag}_cont2.pt", map_location="cpu", weights_only=False)
            with torch.no_grad():
                p_rep.copy_(s1["p_rep"].to(device))
                for b, sb in zip(banks, s1["banks"]):
                    b.copy_(sb.to(device))
            opt.load_state_dict(s1["opt"])
            _set_grads(2002)
            opt.step()
            torch.cuda.synchronize(device)
            _check(_raw_equal(p_rep.detach().cpu(), cont2["p_rep"]), f"{tag}: p_rep mismatch after fresh-process resume")
            for bi, (b, cb) in enumerate(zip(banks, cont2["banks"])):
                _check(_raw_equal(b.detach().cpu(), cb), f"{tag}: bank[{bi}] mismatch after fresh-process resume")
            res_sd = opt.state_dict()
            for pid in cont2["opt"]["state"]:
                for k, vc in cont2["opt"]["state"][pid].items():
                    vr = res_sd["state"][pid][k]
                    if torch.is_tensor(vc):
                        _check(_raw_equal(vr.cpu(), vc.cpu()), f"{tag}: opt[{pid}][{k}] mismatch")
                    else:
                        _check(vr == vc, f"{tag}: opt[{pid}][{k}]: {vr} != {vc}")
    dist.barrier()
    if rank == 0:
        print(f"GATE1_{mode.upper()}_MULTIREPLICA_3CASES_OK", flush=True)

dist.barrier()
dist.destroy_process_group()
