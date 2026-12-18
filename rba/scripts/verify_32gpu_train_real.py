"""Streaming comparator for REAL `torchrun -m nexttransformer.train` deterministic runs.

Memory-bounded (< 4 GiB host RAM even for 32-rank dense_full checkpoints): streams one rank file
at a time rather than holding 64 rank checkpoints in memory simultaneously.

Hardened Gate-0 checks:
- Handles NumPy `ndarray` (e.g. `np.random.get_state()`) via strict dtype/shape/`tobytes()` hashing.
- Rejects duplicate train step events in `metrics.jsonl` and requires complete steps `1..N`.
- Verifies `complete.json` step/world_size, `provenance.json` (deterministic attention / speedups),
  and `--expect-resume` (`resume_*.json` presence & distinct directories) for resume equivalence checks.
- Validates `shard_world` divisibility, per-rank `sharding_layout`, every shard's shape & dtype
  before reconstruction, cross-node replica agreement, full `param_groups`, and AdamW `step` counters.
- Automatically enforces per-rank exact raw-byte optimizer state equality whenever
  `expect_ref_shard_world == expect_cand_shard_world`.
"""
import argparse, hashlib, json, math, struct, sys
from pathlib import Path
import numpy as np
import torch


def _raw_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _float_bit_equal(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and struct.pack("!d", float(a)) == struct.pack("!d", float(b))


def _canonical_hash(obj, h=None):
    """Exact recursive raw-byte hash covering PyTorch tensors, NumPy ndarrays, floats, dicts, tuples, lists."""
    if h is None:
        h = hashlib.sha256()
    if torch.is_tensor(obj):
        t = obj.detach().cpu().contiguous()
        h.update(f"T:{t.dtype}:{list(t.shape)}:".encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    elif isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        h.update(f"NP:{arr.dtype.str}:{list(arr.shape)}:".encode())
        h.update(arr.tobytes())
    elif isinstance(obj, np.generic):
        h.update(f"NPS:{obj.dtype.str}:".encode())
        h.update(obj.tobytes())
    elif isinstance(obj, dict):
        h.update(b"D{")
        for k in sorted(obj.keys(), key=lambda x: (type(x).__name__, str(x))):
            _canonical_hash(k, h)
            h.update(b":")
            _canonical_hash(obj[k], h)
            h.update(b",")
        h.update(b"}")
    elif isinstance(obj, tuple):
        h.update(b"TU(")
        for item in obj:
            _canonical_hash(item, h)
            h.update(b",")
        h.update(b")")
    elif isinstance(obj, list):
        h.update(b"LI[")
        for item in obj:
            _canonical_hash(item, h)
            h.update(b",")
        h.update(b"]")
    elif isinstance(obj, bytes):
        h.update(f"BY:{len(obj)}:".encode() + obj)
    elif isinstance(obj, bool):
        h.update(b"B1" if obj else b"B0")
    elif isinstance(obj, int):
        h.update(f"I:{obj}".encode())
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            h.update(f"F_NONFINITE:{obj!r}".encode())
        else:
            h.update(b"F:" + struct.pack("!d", obj))
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        h.update(f"S:{len(b)}:".encode() + b)
    elif obj is None:
        h.update(b"NONE")
    else:
        raise TypeError(f"unsupported type in canonical hash: {type(obj).__name__}")
    return h.hexdigest()


def _load_train_events(run_dir: Path, expected_steps: int):
    events = {}
    duplicates = []
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("event") == "train":
            s = ev["step"]
            if s in events:
                duplicates.append(s)
            events[s] = ev
    expected = list(range(1, expected_steps + 1))
    return events, sorted(events.keys()) == expected and not duplicates, duplicates


def _reconstruct_ckpt_streaming(ckpt_dir: Path, model_sd: dict, world: int, expected_shard_world: int, expected_step: int, hash_exact_opt: bool):
    """Stream rank_0000..rank_{world-1}.pt one file at a time (< 4 GiB RAM peak)."""
    issues = []
    if world <= 0 or expected_shard_world <= 0 or world % expected_shard_world != 0:
        return {}, {}, [], [], [], [f"invalid world/shard_world: {world}/{expected_shard_world}"]

    expect_intra = expected_shard_world < world
    n_nodes = world // expected_shard_world
    full = {}
    adamw_steps = {}
    pg0 = None
    rank_aux_hashes = []
    rank_opt_hashes = []

    # Node-0 shard accumulators (freed as soon as node 0 completes)
    adamw_node0_shards = {}
    muon_node0_shards = {}
    group_specs = []  # parsed once from rank 0

    for r in range(world):
        rf = torch.load(ckpt_dir / f"rank_{r:04d}.pt", map_location="cpu", weights_only=False)
        for req_field in ("optimizer", "rng", "routing_rng", "data"):
            if req_field not in rf:
                issues.append(f"r{r}:missing_field_{req_field}")
        rank_aux_hashes.append({
            "rng": _canonical_hash(rf.get("rng")),
            "routing_rng": _canonical_hash(rf.get("routing_rng")),
            "data": _canonical_hash(rf.get("data")),
        })
        sd = rf["optimizer"]
        if hash_exact_opt:
            rank_opt_hashes.append(_canonical_hash(sd))

        layout = sd.get("sharding_layout")
        if expect_intra:
            if not isinstance(layout, dict) or (
                layout.get("intra_node") is not True
                or layout.get("world_size") != world
                or layout.get("shard_world") != expected_shard_world
                or layout.get("shard_rank") != r % expected_shard_world
            ):
                issues.append(f"r{r}:bad_layout({layout})")
        else:
            if layout is not None:
                issues.append(f"r{r}:unexpected_layout({layout})")

        if r == 0:
            pg0 = sd["param_groups"]
            for gi, g in enumerate(pg0):
                kind = g["kind"]
                pids = g["params"]
                pnames = g.get("parameter_names", [])
                if len(pnames) != len(pids):
                    issues.append(f"g{gi}:parameter_names_len")
                    continue
                group_specs.append((gi, kind, pids, pnames))
        else:
            if sd["param_groups"] != pg0:
                issues.append(f"param_groups.r{r}")

        nd = r // expected_shard_world
        lr = r % expected_shard_world

        for gi, kind, pids, pnames in group_specs:
            if kind == "adamw":
                for pi, (pid, pname) in enumerate(zip(pids, pnames)):
                    shp = tuple(model_sd[pname].shape)
                    st = sd["state"].get(pid)
                    if not isinstance(st, dict) or st.get("step") != expected_step or type(st.get("step")) is not int:
                        issues.append(f"r{r}.{pname}:step({st.get('step') if isinstance(st, dict) else None})")
                        continue
                    if r == 0:
                        adamw_steps[pname] = st["step"]
                    for key in ("exp_avg", "exp_avg_sq"):
                        t = st.get(key)
                        fkey = f"adamw.{pname}.{key}"
                        if not torch.is_tensor(t):
                            issues.append(f"r{r}.{fkey}:not_tensor")
                            continue
                        if tuple(t.shape) == shp:
                            if r == 0:
                                full[fkey] = t.clone()
                            elif fkey in full and not _raw_equal(t, full[fkey]):
                                issues.append(f"{fkey}.r{r}:replica_mismatch")
                        else:
                            exp_s = (shp[0] // expected_shard_world, *shp[1:])
                            if tuple(t.shape) != exp_s:
                                issues.append(f"r{r}.{fkey}:bad_shard_shape({tuple(t.shape)}!={exp_s})")
                                continue
                            if nd == 0:
                                lst = adamw_node0_shards.setdefault(fkey, [])
                                if lst and t.dtype != lst[0].dtype:
                                    issues.append(f"r{r}.{fkey}:dtype_mismatch")
                                    continue
                                lst.append(t.clone())
                            else:
                                if fkey not in full:
                                    issues.append(f"r{r}.{fkey}:missing_node0")
                                    continue
                                sl = full[fkey][lr * exp_s[0]:(lr + 1) * exp_s[0]]
                                if not _raw_equal(t, sl):
                                    issues.append(f"{fkey}.node{nd}.lr{lr}:replica_mismatch")
            elif kind == "muon" and pids:
                pid0 = pids[0]
                n_params = len(pids)
                st = sd["state"].get(pid0)
                if not isinstance(st, dict):
                    issues.append(f"r{r}.muon.g{gi}:missing_state")
                    continue
                for key in ("momentum_buffer", "second_momentum_buffer"):
                    t = st.get(key)
                    fkey = f"muon.g{gi}.{key}"
                    if not torch.is_tensor(t):
                        issues.append(f"r{r}.{fkey}:not_tensor")
                        continue
                    if nd == 0:
                        lst = muon_node0_shards.setdefault(fkey, [])
                        if lst and (tuple(t.shape) != tuple(lst[0].shape) or t.dtype != lst[0].dtype):
                            issues.append(f"r{r}.{fkey}:bad_shard({t.dtype}{tuple(t.shape)})")
                            continue
                        lst.append(t.clone())
                    else:
                        if fkey not in full:
                            issues.append(f"r{r}.{fkey}:missing_node0")
                            continue
                        chunk = t.shape[0]
                        lo = lr * chunk
                        hi = min(lo + chunk, n_params)
                        if hi > lo:
                            if not _raw_equal(t[:hi - lo], full[fkey][lo:hi]):
                                issues.append(f"{fkey}.node{nd}.lr{lr}:replica_mismatch")

        # Finalize node-0 concatenated moments as soon as the last rank of node 0 finishes
        if r == expected_shard_world - 1:
            for fkey, lst in adamw_node0_shards.items():
                if len(lst) == expected_shard_world:
                    full[fkey] = torch.cat(lst, dim=0)
                else:
                    issues.append(f"{fkey}:incomplete_node0_shards({len(lst)})")
            adamw_node0_shards.clear()
            for gi, kind, pids, _ in group_specs:
                if kind == "muon" and pids:
                    n_params = len(pids)
                    for key in ("momentum_buffer", "second_momentum_buffer"):
                        fkey = f"muon.g{gi}.{key}"
                        lst = muon_node0_shards.get(fkey, [])
                        if len(lst) == expected_shard_world:
                            full[fkey] = torch.cat(lst, dim=0)[:n_params]
                        else:
                            issues.append(f"{fkey}:incomplete_node0_shards({len(lst)})")
            muon_node0_shards.clear()

        del rf, sd

    return rank_aux_hashes, rank_opt_hashes, full, adamw_steps, pg0, issues


def compare_runs(
    ref_dir, cand_dir, label, world, step,
    expect_ref_shard_world=32, expect_cand_shard_world=8,
    expected_weight_tensors=169, expected_adamw=19, expected_moments=46,
    same_layout_exact_opt=False,
    expect_cand_speedups=None, expect_cand_resume=False, require_deterministic_attn=True,
):
    ref_p, cand_p = Path(ref_dir).resolve(), Path(cand_dir).resolve()
    problems = []
    if ref_p == cand_p:
        problems.append("ref_dir and cand_dir are the same directory")

    # Check provenance / resume markers when present
    if expect_cand_resume:
        resumes = sorted(cand_p.glob("resume_*.json"))
        if not resumes:
            problems.append("expected resume_*.json in resumed candidate directory, found none")
    for tag, d in (("ref", ref_p), ("cand", cand_p)):
        prov_p = d / "provenance.json"
        if prov_p.exists():
            prov = json.loads(prov_p.read_text())
            if require_deterministic_attn:
                na = prov.get("software", {}).get("native_attention") or prov.get("native_attention")
                if na == "fa3":
                    problems.append(f"{tag} provenance reports non-deterministic FA3 attention")
            if tag == "cand" and expect_cand_speedups is not None:
                sp = prov.get("software", {}).get("speedups", "")
                if sp != expect_cand_speedups:
                    problems.append(f"cand provenance speedups {sp!r} != expected {expect_cand_speedups!r}")

    r_evs, r_ev_ok, r_dups = _load_train_events(ref_p, step)
    c_evs, c_ev_ok, c_dups = _load_train_events(cand_p, step)
    if not r_ev_ok or not c_ev_ok:
        problems.append(f"train events incomplete/duplicated: ref={sorted(r_evs)} dups={r_dups}, cand={sorted(c_evs)} dups={c_dups}")

    event_diffs = []
    for s in range(1, step + 1):
        if s not in r_evs or s not in c_evs:
            continue
        for k in ("loss", "lm_loss", "aux_loss", "grad_norm"):
            if not _float_bit_equal(r_evs[s][k], c_evs[s][k]):
                event_diffs.append(f"step{s}.{k}({r_evs[s][k]!r} vs {c_evs[s][k]!r})")
        for k in ("input_tokens", "theory_flops"):
            if r_evs[s][k] != c_evs[s][k]:
                event_diffs.append(f"step{s}.{k}({r_evs[s][k]!r} vs {c_evs[s][k]!r})")
    if event_diffs:
        problems.extend(event_diffs[:10])

    ckpt_name = f"checkpoint_{step:08d}"
    r_ckpt, c_ckpt = ref_p / ckpt_name, cand_p / ckpt_name
    for tag, ck in (("ref", r_ckpt), ("cand", c_ckpt)):
        comp_p = ck / "complete.json"
        if not comp_p.exists():
            problems.append(f"{tag}: missing complete.json in {ck.name}")
        else:
            comp = json.loads(comp_p.read_text())
            if comp.get("step") != step or comp.get("world_size") != world:
                problems.append(f"{tag}: complete.json step/world mismatch: {comp.get('step')}/{comp.get('world_size')}")

    r_m = torch.load(r_ckpt / "model.pt", map_location="cpu", weights_only=False)
    c_m = torch.load(c_ckpt / "model.pt", map_location="cpu", weights_only=False)
    if r_m["world_size"] != world or c_m["world_size"] != world:
        problems.append(f"world_size mismatch: {r_m['world_size']} / {c_m['world_size']} != {world}")
    if r_m["state"]["step"] != step or c_m["state"]["step"] != step:
        problems.append(f"model.state.step mismatch: {r_m['state']['step']} / {c_m['state']['step']} != {step}")
    for k in ("step", "input_tokens", "next_global_sequence"):
        if r_m["state"][k] != c_m["state"][k]:
            problems.append(f"model.state.{k}: {r_m['state'][k]} != {c_m['state'][k]}")
    if expect_cand_speedups is not None:
        c_sw_sp = c_m["state"].get("software", {}).get("speedups", "")
        if c_sw_sp != expect_cand_speedups:
            problems.append(f"cand model.pt software.speedups {c_sw_sp!r} != {expect_cand_speedups!r}")

    rw, cw = r_m["model"], c_m["model"]
    if expected_weight_tensors and len(rw) != expected_weight_tensors:
        problems.append(f"weight tensor count {len(rw)} != {expected_weight_tensors}")
    w_diffs = [k for k in sorted(set(rw) | set(cw)) if k not in rw or k not in cw or not _raw_equal(rw[k], cw[k])]
    if w_diffs:
        problems.append(f"weight_diffs({len(w_diffs)}): {w_diffs[:5]}")

    exact_opt = same_layout_exact_opt or (expect_ref_shard_world == expect_cand_shard_world)
    r_aux, r_opt_h, rm, r_steps, r_pg, r_issues = _reconstruct_ckpt_streaming(r_ckpt, rw, world, expect_ref_shard_world, step, exact_opt)
    c_aux, c_opt_h, cm, c_steps, c_pg, c_issues = _reconstruct_ckpt_streaming(c_ckpt, cw, world, expect_cand_shard_world, step, exact_opt)
    if r_issues:
        problems.append(f"ref_opt_issues: {r_issues[:5]}")
    if c_issues:
        problems.append(f"cand_opt_issues: {c_issues[:5]}")
    if expected_adamw and len(r_steps) != expected_adamw:
        problems.append(f"adamw_steps count {len(r_steps)} != {expected_adamw}")
    if expected_moments and len(rm) != expected_moments:
        problems.append(f"moment count {len(rm)} != {expected_moments}")
    if r_steps != c_steps:
        problems.append("adamw_steps mismatch")
    if r_pg != c_pg:
        problems.append("param_groups mismatch")

    m_diffs = [k for k in sorted(set(rm) | set(cm)) if k not in rm or k not in cm or not _raw_equal(rm[k], cm[k])]
    if m_diffs:
        problems.append(f"moment_diffs({len(m_diffs)}): {m_diffs[:5]}")

    rank_state_diffs = []
    for r in range(world):
        if r >= len(r_aux) or r >= len(c_aux):
            rank_state_diffs.append(f"r{r}:missing_aux")
            continue
        for field in ("rng", "routing_rng", "data"):
            if r_aux[r][field] != c_aux[r][field]:
                rank_state_diffs.append(f"r{r}.{field}")
        if exact_opt and (r >= len(r_opt_h) or r >= len(c_opt_h) or r_opt_h[r] != c_opt_h[r]):
            rank_state_diffs.append(f"r{r}.optimizer_exact")
    if rank_state_diffs:
        problems.append(f"rank_state_diffs({len(rank_state_diffs)}): {rank_state_diffs[:5]}")

    ok = len(problems) == 0
    res = {
        "label": label,
        "world": world,
        "step": step,
        "ref_shard_world": expect_ref_shard_world,
        "cand_shard_world": expect_cand_shard_world,
        "exact_opt_checked": exact_opt,
        "events_checked": len(r_evs),
        "event_diffs": len(event_diffs),
        "weight_tensors_checked": len(rw),
        "weight_diff_tensors": len(w_diffs),
        "moment_tensors_checked": len(rm),
        "moment_diff_tensors": len(m_diffs),
        "adamw_steps_checked": len(r_steps),
        "rank_state_diffs": len(rank_state_diffs),
        "problems": problems,
        "bitwise_identical": ok,
    }
    print(json.dumps(res, indent=2), flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--expect-ref-shard-world", type=int, default=32)
    ap.add_argument("--expect-cand-shard-world", type=int, default=8)
    ap.add_argument("--expected-weight-tensors", type=int, default=169)
    ap.add_argument("--expected-adamw", type=int, default=19)
    ap.add_argument("--expected-moments", type=int, default=46)
    ap.add_argument("--same-layout-exact-opt", action="store_true")
    ap.add_argument("--expect-cand-speedups", default=None)
    ap.add_argument("--expect-cand-resume", action="store_true")
    ap.add_argument("--allow-non-deterministic-attn", action="store_true")
    args = ap.parse_args()
    sys.exit(
        0
        if compare_runs(
            args.ref, args.cand, args.label, args.world, args.step,
            args.expect_ref_shard_world, args.expect_cand_shard_world,
            args.expected_weight_tensors, args.expected_adamw, args.expected_moments,
            args.same_layout_exact_opt, args.expect_cand_speedups, args.expect_cand_resume,
            not args.allow_non_deterministic_attn,
        )
        else 1
    )
