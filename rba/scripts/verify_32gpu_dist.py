"""32-GPU (4x8) distributed bitwise check: upstream 1x32 vs PR 4x8 (default & exact).

Hardened Gate-0 comparator:
- Verifies repo tree_digest on every rank and requires `_wrap_ddp` on candidate arms.
- Enforces hard cardinality & layout invariants (169 weights, 10 param groups, 19 AdamW params,
  46 reconstructed moments, ref shard_world=32, cand shard_world=8 with shard_rank=r%8 on EVERY rank).
- Enforces pre-step finite grad_norm check and strict float-bit equality (`struct.pack("!d")`).
- Cross-checks rank-0 full weights against saved fingerprints and verifies all 32 ranks' fingerprints,
  raw-byte & dtype equality (`view(torch.uint8)`), AdamW `step` counters, and full `param_groups`.
"""
import argparse, hashlib, json, math, os, struct, sys
from pathlib import Path
import torch
import torch.distributed as dist

_SKIP_DIRS = {".agent-work", ".git", ".venv", "__pycache__", "figures", "outputs", "wandb"}


def _tree_digest(repo_dir: Path) -> str:
    """Exact match to frozen judge `bench/bench.py:tree_digest` (`Path` sort + symlink exclusion)."""
    h = hashlib.sha256()
    tree = Path(repo_dir)
    for f in sorted(tree.rglob("*")):
        rel = f.relative_to(tree)
        if any(part in _SKIP_DIRS for part in rel.parts) or f.is_symlink() or not f.is_file():
            continue
        fh = hashlib.sha256(f.read_bytes()).hexdigest()
        h.update(str(rel).encode() + b"\0" + fh.encode() + b"\n")
    return h.hexdigest()


def _raw_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _float_bit_equal(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and struct.pack("!d", a) == struct.pack("!d", b)


def _float_list_bit_equal(xs, ys) -> bool:
    return len(xs) == len(ys) and len(xs) > 0 and all(_float_bit_equal(x, y) for x, y in zip(xs, ys))


def _tensor_fingerprint(t: torch.Tensor) -> dict:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return {"dtype": str(t.dtype), "shape": list(t.shape), "sha256": hashlib.sha256(raw).hexdigest()}


def run_arm(repo_dir, speedups_flag, out_dir, require_pr_wrapper=False, expected_tree_digest=""):
    repo_path = Path(repo_dir).resolve()
    digest = _tree_digest(repo_path)
    if expected_tree_digest and digest != expected_tree_digest:
        raise RuntimeError(f"tree_digest mismatch for {repo_path}: got {digest}, expected {expected_tree_digest}")

    sys.path.insert(0, str(repo_path))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from nanochat import flash_attention
    if flash_attention.USE_FA3:
        raise RuntimeError("FA3 must be disabled for deterministic attention!")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.use_deterministic_algorithms(True)
    if speedups_flag:
        from nexttransformer.runtime import speedups
        speedups.install(speedups_flag)

    from nexttransformer.protocol.spec import Protocol
    from nexttransformer.models.native.config import NativeTrainConfig
    from nexttransformer.protocol.admission import admit_config
    from nexttransformer.models.lm import build_model
    from nexttransformer.training.optimizer import build_optimizer
    from nexttransformer.native.optimizer import set_schedule
    from nexttransformer import train as train_mod
    from nexttransformer.training import sharded as sharded_mod
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)

    p, tc = Protocol(), NativeTrainConfig()
    config, _ = admit_config(repo_path / "configs/baseline/dense_full.json")
    model = build_model(config, device, seed=p.seed)
    model.set_training_stage(0)

    if hasattr(train_mod, "_wrap_ddp"):
        ddp = train_mod._wrap_ddp(model, device, world)
        wrapper_kind = "pr._wrap_ddp"
    else:
        if require_pr_wrapper:
            raise RuntimeError(f"candidate repo {repo_path} is missing train._wrap_ddp!")
        ddp = DDP(model, device_ids=[device.index], broadcast_buffers=False)
        wrapper_kind = "ref.default_ddp"

    optimizer = build_optimizer(model, tc)
    model.train()
    g = torch.Generator(device=device).manual_seed(5200 + rank)
    rows = [torch.randint(32768, (1, 2049), device=device, generator=g) for _ in range(5)][1:]

    # Warm-up dummy backward
    optimizer.zero_grad(set_to_none=True)
    x0 = torch.zeros((1, 2048), device=device, dtype=torch.long)
    y0 = torch.zeros((1, 2048), device=device, dtype=torch.long)
    ddp(x0, y0).backward()
    optimizer.zero_grad(set_to_none=True)

    out_path = Path(out_dir)
    if rank == 0:
        out_path.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    losses, grad_norms = [], []
    for step in range(2):
        model.set_step(step)
        optimizer.zero_grad(set_to_none=True)
        set_schedule(optimizer, step, tc)
        step_loss = torch.zeros((), device=device, dtype=torch.float64)
        for micro in range(2):
            row = rows[step * 2 + micro]
            x, y = row[:, :-1], row[:, 1:]
            model.set_row_offset(step * world * 2 + rank * 2 + micro)
            ctx = ddp.no_sync() if micro == 0 else torch.enable_grad()
            with ctx:
                loss = ddp(x, y)
                (loss / 2).backward()
            step_loss += loss.detach().double() / (2 * world)
        totals_work = dist.all_reduce(step_loss, async_op=True)
        try:
            grads = [pm.grad for pm in model.parameters() if pm.grad is not None]
            gn = float(torch.nn.utils.get_total_norm(grads, norm_type=2.0, error_if_nonfinite=False))
            del grads
        finally:
            totals_work.wait()
        if not math.isfinite(gn):
            raise RuntimeError(f"non-finite grad norm {gn} on rank {rank} step {step}")
        optimizer.step()
        torch.cuda.synchronize(device)
        loss_val = float(step_loss.item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"non-finite loss {loss_val} on rank {rank} step {step}")
        losses.append(loss_val)
        grad_norms.append(gn)

        sd = model.state_dict()
        if rank == 0:
            torch.save({k: v.detach().cpu() for k, v in sd.items()}, out_path / f"weights_step{step+1}.pt")
            meta = [
                {
                    "kind": g_["kind"],
                    "n_params": len(g_["params"]),
                    "shapes": [list(pm.shape) for pm in g_["params"]],
                    "dtypes": [str(pm.dtype) for pm in g_["params"]],
                }
                for g_ in optimizer.param_groups
            ]
            (out_path / "group_meta.json").write_text(json.dumps(meta, indent=2))
        fp = {k: _tensor_fingerprint(v) for k, v in sd.items()}
        (out_path / f"weight_fp_step{step+1}_rank{rank}.json").write_text(json.dumps(fp, sort_keys=True))
        torch.save(optimizer.state_dict(), out_path / f"opt_step{step+1}_rank{rank}.pt")

    env_meta = {
        "rank": rank,
        "world": world,
        "tree_digest": digest,
        "wrapper": wrapper_kind,
        "train_file": str(Path(train_mod.__file__).resolve()),
        "sharded_file": str(Path(sharded_mod.__file__).resolve()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        "use_fa3": bool(flash_attention.USE_FA3),
        "speedups": speedups_flag,
        "losses": losses,
        "grad_norms": grad_norms,
    }
    (out_path / f"summary_rank{rank}.json").write_text(json.dumps(env_meta, indent=2))
    if rank == 0:
        (out_path / "summary.json").write_text(json.dumps(env_meta, indent=2))
    dist.barrier()
    dist.destroy_process_group()


def reconstruct_optimizer_state(arm_dir, step, world, expected_shard_world, expected_groups=10, expected_adamw=19, expected_moments=46):
    arm_p = Path(arm_dir)
    meta = json.loads((arm_p / "group_meta.json").read_text())
    issues = []
    if not isinstance(meta, list) or len(meta) == 0:
        issues.append("group_meta.json is empty")
        return {}, {}, [], issues, -1
    if expected_groups and len(meta) != expected_groups:
        issues.append(f"param group count {len(meta)} != expected {expected_groups}")

    rank_sds = [torch.load(arm_p / f"opt_step{step}_rank{r}.pt", map_location="cpu", weights_only=False) for r in range(world)]
    # Validate sharding_layout on EVERY single rank (not just rank 0!).
    expect_intra = expected_shard_world < world
    for r, sd in enumerate(rank_sds):
        layout = sd.get("sharding_layout")
        if expect_intra:
            if not isinstance(layout, dict):
                issues.append(f"r{r}: missing sharding_layout for expected shard_world={expected_shard_world}")
            else:
                if (layout.get("intra_node") is not True
                        or layout.get("world_size") != world
                        or layout.get("shard_world") != expected_shard_world
                        or layout.get("shard_rank") != r % expected_shard_world):
                    issues.append(f"r{r}: unexpected sharding_layout {layout}")
        else:
            if layout is not None:
                issues.append(f"r{r}: unexpected sharding_layout {layout} on default world layout")

    shard_world = expected_shard_world
    if world % shard_world != 0:
        issues.append(f"world {world} not divisible by shard_world {shard_world}")
        return {}, {}, [], issues, shard_world
    n_groups_nodes = world // shard_world

    pg0 = rank_sds[0]["param_groups"]
    if len(pg0) != len(meta):
        issues.append(f"rank0 param_groups len {len(pg0)} != group_meta len {len(meta)}")
        return {}, {}, pg0, issues, shard_world
    for r in range(1, world):
        if rank_sds[r]["param_groups"] != pg0:
            issues.append(f"param_groups.r{r}")

    full = {}
    adamw_steps = {}
    for gi, gm in enumerate(meta):
        kind = gm["kind"]
        pids = pg0[gi]["params"]
        shapes = [tuple(s) for s in gm["shapes"]]
        if len(pids) != len(shapes) or len(pids) != gm["n_params"]:
            issues.append(f"g{gi}: pids/shapes/n_params length mismatch")
            continue
        if kind == "adamw":
            for pi, (pid, shp) in enumerate(zip(pids, shapes)):
                st0 = rank_sds[0]["state"].get(pid)
                if not isinstance(st0, dict) or "step" not in st0:
                    issues.append(f"g{gi}.p{pi}: missing rank0 adamw state/step")
                    continue
                step0 = st0["step"]
                if not isinstance(step0, int) or isinstance(step0, bool) or step0 != step:
                    issues.append(f"g{gi}.p{pi}: rank0 step {step0!r} != expected {step}")
                for r in range(1, world):
                    st_r = rank_sds[r]["state"].get(pid)
                    if not isinstance(st_r, dict) or st_r.get("step") != step0 or type(st_r.get("step")) is not int:
                        issues.append(f"g{gi}.p{pi}.step.r{r}")
                adamw_steps[f"adamw.g{gi}.p{pi}.step"] = step0
                for key in ("exp_avg", "exp_avg_sq"):
                    t0 = st0.get(key)
                    if not torch.is_tensor(t0):
                        issues.append(f"g{gi}.p{pi}.{key}.r0:not_tensor")
                        continue
                    if tuple(t0.shape) == shp:
                        for r in range(1, world):
                            tr = rank_sds[r]["state"].get(pid, {}).get(key)
                            if not torch.is_tensor(tr) or not _raw_equal(t0, tr):
                                issues.append(f"g{gi}.p{pi}.{key}.r{r}")
                        full[f"adamw.g{gi}.p{pi}.{key}"] = t0
                    else:
                        exp_shard_shp = (shp[0] // shard_world, *shp[1:])
                        shards0 = []
                        bad_shard = False
                        for lr in range(shard_world):
                            t = rank_sds[lr]["state"].get(pid, {}).get(key)
                            if not torch.is_tensor(t) or tuple(t.shape) != exp_shard_shp or t.dtype != t0.dtype:
                                issues.append(f"g{gi}.p{pi}.{key}.r{lr}:bad_shard")
                                bad_shard = True
                                break
                            shards0.append(t)
                        if bad_shard:
                            continue
                        node0 = torch.cat(shards0, dim=0)
                        for nd in range(1, n_groups_nodes):
                            nd_shards = []
                            for lr in range(shard_world):
                                t = rank_sds[nd * shard_world + lr]["state"].get(pid, {}).get(key)
                                if not torch.is_tensor(t) or tuple(t.shape) != exp_shard_shp or t.dtype != t0.dtype:
                                    issues.append(f"g{gi}.p{pi}.{key}.node{nd}.lr{lr}:bad_shard")
                                    nd_shards = None
                                    break
                                nd_shards.append(t)
                            if nd_shards is None or not _raw_equal(node0, torch.cat(nd_shards, dim=0)):
                                issues.append(f"g{gi}.p{pi}.{key}.node{nd}")
                        full[f"adamw.g{gi}.p{pi}.{key}"] = node0
        elif kind == "muon" and pids:
            pid0 = pids[0]
            n_params = gm["n_params"]
            for key in ("momentum_buffer", "second_momentum_buffer"):
                t0 = rank_sds[0]["state"].get(pid0, {}).get(key)
                if not torch.is_tensor(t0):
                    issues.append(f"muon.g{gi}.{key}.r0:not_tensor")
                    continue
                shards0 = []
                bad_shard = False
                for lr in range(shard_world):
                    t = rank_sds[lr]["state"].get(pid0, {}).get(key)
                    if not torch.is_tensor(t) or tuple(t.shape) != tuple(t0.shape) or t.dtype != t0.dtype:
                        issues.append(f"muon.g{gi}.{key}.r{lr}:bad_shard")
                        bad_shard = True
                        break
                    shards0.append(t)
                if bad_shard:
                    continue
                node0 = torch.cat(shards0, dim=0)[:n_params]
                for nd in range(1, n_groups_nodes):
                    nd_shards = []
                    for lr in range(shard_world):
                        t = rank_sds[nd * shard_world + lr]["state"].get(pid0, {}).get(key)
                        if not torch.is_tensor(t) or tuple(t.shape) != tuple(t0.shape) or t.dtype != t0.dtype:
                            issues.append(f"muon.g{gi}.{key}.node{nd}.lr{lr}:bad_shard")
                            nd_shards = None
                            break
                        nd_shards.append(t)
                    if nd_shards is None or not _raw_equal(node0, torch.cat(nd_shards, dim=0)[:n_params]):
                        issues.append(f"muon.g{gi}.{key}.node{nd}")
                full[f"muon.g{gi}.{key}"] = node0

    if expected_adamw and len(adamw_steps) != expected_adamw:
        issues.append(f"adamw_steps count {len(adamw_steps)} != expected {expected_adamw}")
    if expected_moments and len(full) != expected_moments:
        issues.append(f"reconstructed moments count {len(full)} != expected {expected_moments}")
    return full, adamw_steps, pg0, issues, shard_world


def compare_arms(
    ref_dir, cand_dir, label, world,
    expect_ref_shard_world=32, expect_cand_shard_world=8,
    expected_weight_tensors=169, expected_groups=10, expected_adamw=19, expected_moments=46,
    expected_ref_digest="", expected_cand_digest="",
    expected_cand_wrapper="", expected_cand_speedups=None,
):
    if world <= 0:
        raise ValueError(f"--world must be positive, got {world}")
    ref_p, cand_p = Path(ref_dir), Path(cand_dir)
    r_sum = json.loads((ref_p / "summary.json").read_text())
    c_sum = json.loads((cand_p / "summary.json").read_text())
    if r_sum.get("world") != world or c_sum.get("world") != world:
        raise ValueError(f"world mismatch: cli={world}, ref={r_sum.get('world')}, cand={c_sum.get('world')}")

    problems = []
    if expected_ref_digest and r_sum.get("tree_digest") != expected_ref_digest:
        problems.append(f"ref tree_digest mismatch: {r_sum.get('tree_digest')}")
    if expected_cand_digest and c_sum.get("tree_digest") != expected_cand_digest:
        problems.append(f"cand tree_digest mismatch: {c_sum.get('tree_digest')}")
    if expected_cand_wrapper and c_sum.get("wrapper") != expected_cand_wrapper:
        problems.append(f"cand wrapper mismatch: {c_sum.get('wrapper')} != {expected_cand_wrapper}")
    if expected_cand_speedups is not None and c_sum.get("speedups") != expected_cand_speedups:
        problems.append(f"cand speedups mismatch: {c_sum.get('speedups')!r} != {expected_cand_speedups!r}")
    if r_sum.get("use_fa3") is not False or c_sum.get("use_fa3") is not False:
        problems.append(f"use_fa3 must be False: ref={r_sum.get('use_fa3')} cand={c_sum.get('use_fa3')}")

    r_sum_r0 = json.loads((ref_p / "summary_rank0.json").read_text())
    c_sum_r0 = json.loads((cand_p / "summary_rank0.json").read_text())
    if r_sum != r_sum_r0:
        problems.append("ref summary.json != summary_rank0.json")
    if c_sum != c_sum_r0:
        problems.append("cand summary.json != summary_rank0.json")

    all_rank_losses_equal = _float_list_bit_equal(r_sum["losses"], c_sum["losses"]) and len(r_sum["losses"]) == 2
    all_rank_grad_norms_equal = _float_list_bit_equal(r_sum["grad_norms"], c_sum["grad_norms"]) and len(r_sum["grad_norms"]) == 2
    for r in range(world):
        rs_r = json.loads((ref_p / f"summary_rank{r}.json").read_text())
        cs_r = json.loads((cand_p / f"summary_rank{r}.json").read_text())
        if rs_r.get("rank") != r or rs_r.get("world") != world or cs_r.get("rank") != r or cs_r.get("world") != world:
            problems.append(f"summary_rank{r} metadata mismatch")
        if rs_r.get("tree_digest") != r_sum.get("tree_digest") or cs_r.get("tree_digest") != c_sum.get("tree_digest"):
            problems.append(f"rank{r} tree_digest mismatch")
        if not (_float_list_bit_equal(rs_r["losses"], r_sum["losses"]) and _float_list_bit_equal(cs_r["losses"], c_sum["losses"])):
            all_rank_losses_equal = False
        if not (_float_list_bit_equal(rs_r["grad_norms"], r_sum["grad_norms"]) and _float_list_bit_equal(cs_r["grad_norms"], c_sum["grad_norms"])):
            all_rank_grad_norms_equal = False

    res = {
        "label": label,
        "world": world,
        "ref_tree_digest": r_sum.get("tree_digest"),
        "cand_tree_digest": c_sum.get("tree_digest"),
        "ref_wrapper": r_sum.get("wrapper"),
        "cand_wrapper": c_sum.get("wrapper"),
        "losses_equal": all_rank_losses_equal,
        "grad_norms_equal": all_rank_grad_norms_equal,
        "ref_losses": r_sum["losses"],
        "cand_losses": c_sum["losses"],
        "ref_grad_norms": r_sum["grad_norms"],
        "cand_grad_norms": c_sum["grad_norms"],
        "steps": {},
        "problems": problems,
    }
    ok = all_rank_losses_equal and all_rank_grad_norms_equal and not problems

    for step in (1, 2):
        rw = torch.load(ref_p / f"weights_step{step}.pt", map_location="cpu", weights_only=False)
        cw = torch.load(cand_p / f"weights_step{step}.pt", map_location="cpu", weights_only=False)
        if not rw or (expected_weight_tensors and len(rw) != expected_weight_tensors):
            problems.append(f"step{step}: unexpected weight tensor count {len(rw)} != {expected_weight_tensors}")
            ok = False

        recomputed_rw_fp = {k: _tensor_fingerprint(v) for k, v in rw.items()}
        recomputed_cw_fp = {k: _tensor_fingerprint(v) for k, v in cw.items()}
        fp0_ref = json.loads((ref_p / f"weight_fp_step{step}_rank0.json").read_text())
        fp0_cand = json.loads((cand_p / f"weight_fp_step{step}_rank0.json").read_text())
        if fp0_ref != recomputed_rw_fp:
            problems.append(f"step{step}: ref rank0 weight fingerprint disagrees with weights_step{step}.pt")
            ok = False
        if fp0_cand != recomputed_cw_fp:
            problems.append(f"step{step}: cand rank0 weight fingerprint disagrees with weights_step{step}.pt")
            ok = False

        w_diffs, w_elems, w_max = [], 0, 0.0
        for k in sorted(set(rw) | set(cw)):
            if k not in rw or k not in cw or not _raw_equal(rw[k], cw[k]):
                w_diffs.append(k)
                if k in rw and k in cw and rw[k].shape == cw[k].shape and rw[k].dtype == cw[k].dtype:
                    a_b = rw[k].contiguous().view(torch.uint8).reshape(rw[k].numel(), -1)
                    b_b = cw[k].contiguous().view(torch.uint8).reshape(cw[k].numel(), -1)
                    w_elems += int((a_b != b_b).any(dim=-1).sum().item())
                    w_max = max(w_max, float((rw[k].float() - cw[k].float()).abs().max().item()))
                else:
                    w_elems += rw[k].numel() if k in rw else cw[k].numel()
                ok = False

        rank_weight_mismatches = []
        for r in range(world):
            fp_r = json.loads((ref_p / f"weight_fp_step{step}_rank{r}.json").read_text())
            fp_c = json.loads((cand_p / f"weight_fp_step{step}_rank{r}.json").read_text())
            if fp_r != recomputed_rw_fp or fp_c != recomputed_rw_fp:
                rank_weight_mismatches.append(f"r{r}")
                ok = False

        rm, r_steps, r_pg, r_issues, r_sw = reconstruct_optimizer_state(
            ref_dir, step, world, expect_ref_shard_world, expected_groups, expected_adamw, expected_moments
        )
        cm, c_steps, c_pg, c_issues, c_sw = reconstruct_optimizer_state(
            cand_dir, step, world, expect_cand_shard_world, expected_groups, expected_adamw, expected_moments
        )
        m_diffs, m_elems, m_max = [], 0, 0.0
        for k in sorted(set(rm) | set(cm)):
            if k not in rm or k not in cm or not _raw_equal(rm[k], cm[k]):
                m_diffs.append(k)
                if k in rm and k in cm and rm[k].shape == cm[k].shape and rm[k].dtype == cm[k].dtype:
                    a_b = rm[k].contiguous().view(torch.uint8).reshape(rm[k].numel(), -1)
                    b_b = cm[k].contiguous().view(torch.uint8).reshape(cm[k].numel(), -1)
                    m_elems += int((a_b != b_b).any(dim=-1).sum().item())
                    m_max = max(m_max, float((rm[k].float() - cm[k].float()).abs().max().item()))
                else:
                    m_elems += rm[k].numel() if k in rm else cm[k].numel()
                ok = False
        steps_equal = (r_steps == c_steps) and (len(r_steps) == expected_adamw if expected_adamw else len(r_steps) > 0)
        param_groups_equal = (r_pg == c_pg) and (len(r_pg) == expected_groups if expected_groups else len(r_pg) > 0)
        if not steps_equal or not param_groups_equal or r_issues or c_issues:
            ok = False
        res["steps"][f"step{step}"] = {
            "ref_shard_world": r_sw, "cand_shard_world": c_sw,
            "weight_tensors_checked": len(rw),
            "weight_diff_tensors": len(w_diffs), "weight_diff_elems": w_elems, "weight_max_abs": w_max,
            "weight_first_diffs": w_diffs[:5],
            "all_rank_weight_mismatches": len(rank_weight_mismatches),
            "moment_tensors_checked": len(rm), "moment_diff_tensors": len(m_diffs),
            "moment_diff_elems": m_elems, "moment_max_abs": m_max, "moment_first_diffs": m_diffs[:5],
            "adamw_steps_checked": len(r_steps), "adamw_steps_equal": steps_equal,
            "param_groups_equal": param_groups_equal,
            "ref_issues": r_issues[:10], "cand_issues": c_issues[:10],
        }
    res["bitwise_identical"] = ok
    print(json.dumps(res, indent=2), flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("run")
    p1.add_argument("--repo", required=True)
    p1.add_argument("--speedups", default="")
    p1.add_argument("--out", required=True)
    p1.add_argument("--require-pr-wrapper", action="store_true")
    p1.add_argument("--expected-tree-digest", default="")
    p2 = sub.add_parser("compare")
    p2.add_argument("--ref", required=True)
    p2.add_argument("--cand", required=True)
    p2.add_argument("--label", required=True)
    p2.add_argument("--world", type=int, default=32)
    p2.add_argument("--expect-ref-shard-world", type=int, default=32)
    p2.add_argument("--expect-cand-shard-world", type=int, default=8)
    p2.add_argument("--expected-weight-tensors", type=int, default=169)
    p2.add_argument("--expected-groups", type=int, default=10)
    p2.add_argument("--expected-adamw", type=int, default=19)
    p2.add_argument("--expected-moments", type=int, default=46)
    p2.add_argument("--expected-ref-digest", default="")
    p2.add_argument("--expected-cand-digest", default="")
    p2.add_argument("--expected-cand-wrapper", default="")
    p2.add_argument("--expected-cand-speedups", default=None)
    args = ap.parse_args()
    if args.cmd == "run":
        run_arm(args.repo, args.speedups, args.out, args.require_pr_wrapper, args.expected_tree_digest)
    else:
        sys.exit(
            0
            if compare_arms(
                args.ref, args.cand, args.label, args.world,
                args.expect_ref_shard_world, args.expect_cand_shard_world,
                args.expected_weight_tensors, args.expected_groups, args.expected_adamw, args.expected_moments,
                args.expected_ref_digest, args.expected_cand_digest,
                args.expected_cand_wrapper, args.expected_cand_speedups,
            )
            else 1
        )
