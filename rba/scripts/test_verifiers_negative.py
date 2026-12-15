"""Gate-0 negative & positive self-tests for verify_8gpu_dist.py, verify_32gpu_dist.py, and verify_32gpu_train_real.py.

Uses explicit `if not ...: raise RuntimeError` (safe even under `python -O`).
Covers all synthetic comparator negative cases PLUS real trainer comparator positive/negative cases
including identical & mutated NumPy RNG states (`np.random.get_state()`).
"""
import copy, json, sys, tempfile
from pathlib import Path
import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import verify_8gpu_dist as v8
import verify_32gpu_dist as v32
import verify_32gpu_train_real as vtr


def _check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _assert_fails(name, fn):
    try:
        res = fn()
    except (ValueError, RuntimeError):
        return
    if res is not False:
        raise RuntimeError(f"NEGATIVE TEST FAILED TO REJECT: {name}")


def _make_mock_arm(root: Path, world: int, shard_world: int, digest="abc123", wrapper="pr._wrap_ddp", speedups="exact"):
    root.mkdir(parents=True, exist_ok=True)
    w_sd = {"w_adam": torch.ones(16, 4, dtype=torch.float32), "w_muon_0": torch.ones(4, 4, dtype=torch.bfloat16)}
    fp = {k: v8._tensor_fingerprint(v) for k, v in w_sd.items()}
    meta = [
        {"kind": "adamw", "n_params": 1, "shapes": [[16, 4]], "dtypes": ["torch.float32"]},
        {"kind": "muon", "n_params": 1, "shapes": [[4, 4]], "dtypes": ["torch.bfloat16"]},
    ]
    (root / "group_meta.json").write_text(json.dumps(meta))
    for step in (1, 2):
        torch.save(w_sd, root / f"weights_step{step}.pt")
        for r in range(world):
            (root / f"weight_fp_step{step}_rank{r}.json").write_text(json.dumps(fp, sort_keys=True))
            intra = shard_world < world
            adam_shard = torch.ones(16, 4) if intra else torch.ones(16 // shard_world, 4)
            muon_m = torch.ones(1, 4, 4, dtype=torch.bfloat16)
            muon_v = torch.ones(1, 4, 1, dtype=torch.bfloat16)
            opt_sd = {
                "param_groups": [{"kind": "adamw", "params": [0]}, {"kind": "muon", "params": [1]}],
                "state": {
                    0: {"step": step, "exp_avg": adam_shard, "exp_avg_sq": adam_shard.clone()},
                    1: {"momentum_buffer": muon_m, "second_momentum_buffer": muon_v},
                },
            }
            if intra:
                opt_sd["sharding_layout"] = {
                    "intra_node": True,
                    "world_size": world,
                    "shard_world": shard_world,
                    "shard_rank": r % shard_world,
                    "replicated_adamw_max_bytes": 256 * 1024 * 1024,
                }
            torch.save(opt_sd, root / f"opt_step{step}_rank{r}.pt")
    for r in range(world):
        s = {
            "rank": r, "world": world, "tree_digest": digest, "wrapper": wrapper,
            "speedups": speedups, "use_fa3": False,
            "losses": [10.0, 9.5], "grad_norms": [0.5, 0.4],
        }
        (root / f"summary_rank{r}.json").write_text(json.dumps(s))
        if r == 0:
            (root / "summary.json").write_text(json.dumps(s))


def _make_mock_train_run(root: Path, world: int, shard_world: int, step: int, speedups="exact", np_seed=7, with_resume=False):
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for s in range(1, step + 1):
        lines.append(json.dumps({
            "event": "train", "step": s, "loss": 10.0 - 0.1 * s, "lm_loss": 10.0 - 0.1 * s,
            "aux_loss": 0.0, "grad_norm": 0.5, "input_tokens": s * 1024, "theory_flops": s * 1000,
        }))
    (root / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    (root / "provenance.json").write_text(json.dumps({"software": {"native_attention": "sdpa-noflash", "speedups": speedups}}))
    if with_resume:
        (root / "resume_00000001.json").write_text(json.dumps({"from_step": step // 2}))

    ckpt = root / f"checkpoint_{step:08d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "complete.json").write_text(json.dumps({"step": step, "world_size": world, "files": {}}))
    w_sd = {"w_adam": torch.ones(16, 4, dtype=torch.float32), "w_muon_0": torch.ones(4, 4, dtype=torch.bfloat16)}
    torch.save({
        "model": w_sd, "world_size": world,
        "state": {"step": step, "input_tokens": step * 1024, "next_global_sequence": step * 4,
                  "software": {"native_attention": "sdpa-noflash", "speedups": speedups}},
    }, ckpt / "model.pt")
    intra = shard_world < world
    for r in range(world):
        np.random.seed(np_seed + r)
        rng = {"python": (3, (1, 2), None), "numpy": np.random.get_state(), "torch": torch.ByteTensor([1, 2, r])}
        adam_shard = torch.ones(16, 4) if intra else torch.ones(16 // shard_world, 4)
        opt_sd = {
            "param_groups": [
                {"kind": "adamw", "params": [0], "parameter_names": ["w_adam"]},
                {"kind": "muon", "params": [1], "parameter_names": ["w_muon_0"]},
            ],
            "state": {
                0: {"step": step, "exp_avg": adam_shard, "exp_avg_sq": adam_shard.clone()},
                1: {"momentum_buffer": torch.ones(1, 4, 4, dtype=torch.bfloat16),
                    "second_momentum_buffer": torch.ones(1, 4, 1, dtype=torch.bfloat16)},
            },
        }
        if intra:
            opt_sd["sharding_layout"] = {
                "intra_node": True, "world_size": world, "shard_world": shard_world,
                "shard_rank": r % shard_world, "replicated_adamw_max_bytes": 256 * 1024 * 1024,
            }
        torch.save({"optimizer": opt_sd, "rng": rng, "routing_rng": {"r": r}, "data": {"rows": step * 4}}, ckpt / f"rank_{r:04d}.pt")


def run_all_tests():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        # 1. Synthetic comparator positive + 10 negative cases
        ref = base / "ref"
        cand = base / "cand"
        _make_mock_arm(ref, world=4, shard_world=4, digest="refdig", wrapper="ref.default_ddp", speedups="")
        _make_mock_arm(cand, world=4, shard_world=2, digest="canddig", wrapper="pr._wrap_ddp", speedups="exact")
        ok = v32.compare_arms(
            ref, cand, "positive_baseline", world=4,
            expect_ref_shard_world=4, expect_cand_shard_world=2,
            expected_weight_tensors=2, expected_groups=2, expected_adamw=1, expected_moments=4,
            expected_ref_digest="refdig", expected_cand_digest="canddig",
            expected_cand_wrapper="pr._wrap_ddp", expected_cand_speedups="exact",
        )
        _check(ok, "positive synthetic baseline unexpectedly failed!")

        # Neg 1: Delete 1 PID
        c1 = base / "c_del_pid"
        _make_mock_arm(c1, world=4, shard_world=2, digest="canddig")
        sd = torch.load(c1 / "opt_step1_rank1.pt", weights_only=False)
        del sd["state"][1]
        torch.save(sd, c1 / "opt_step1_rank1.pt")
        _assert_fails("delete_pid", lambda: v32.compare_arms(ref, c1, "n1", 4, 4, 2, 2, 2, 1, 4))

        # Neg 2: Tamper rank 3 fingerprint
        c2 = base / "c_tamper_fp"
        _make_mock_arm(c2, world=4, shard_world=2, digest="canddig")
        fp = json.loads((c2 / "weight_fp_step1_rank3.json").read_text())
        fp["w_adam"]["sha256"] = "0" * 64
        (c2 / "weight_fp_step1_rank3.json").write_text(json.dumps(fp))
        _assert_fails("tamper_rank3_fp", lambda: v32.compare_arms(ref, c2, "n2", 4, 4, 2, 2, 2, 1, 4))

        # Neg 3: Delete AdamW step
        c3 = base / "c_del_step"
        _make_mock_arm(c3, world=4, shard_world=2, digest="canddig")
        sd = torch.load(c3 / "opt_step2_rank0.pt", weights_only=False)
        del sd["state"][0]["step"]
        torch.save(sd, c3 / "opt_step2_rank0.pt")
        _assert_fails("delete_adamw_step", lambda: v32.compare_arms(ref, c3, "n3", 4, 4, 2, 2, 2, 1, 4))

        # Neg 4: Candidate falls back to default WORLD
        c4 = base / "c_fallback_world"
        _make_mock_arm(c4, world=4, shard_world=4, digest="canddig")
        _assert_fails("cand_fallback_to_world", lambda: v32.compare_arms(ref, c4, "n4", 4, 4, 2, 2, 2, 1, 4))

        # Neg 5: Empty group_meta.json
        r5, c5 = base / "r_empty_meta", base / "c_empty_meta"
        _make_mock_arm(r5, world=4, shard_world=4)
        _make_mock_arm(c5, world=4, shard_world=2)
        (r5 / "group_meta.json").write_text("[]")
        (c5 / "group_meta.json").write_text("[]")
        _assert_fails("empty_group_meta", lambda: v32.compare_arms(r5, c5, "n5", 4, 4, 2, 2, 2, 1, 4))

        # Neg 6: Both sides +inf loss
        r6, c6 = base / "r_inf", base / "c_inf"
        _make_mock_arm(r6, world=4, shard_world=4)
        _make_mock_arm(c6, world=4, shard_world=2)
        for d in (r6, c6):
            for fn in list(d.glob("summary*.json")):
                s = json.loads(fn.read_text())
                s["losses"] = [float("inf"), 9.5]
                fn.write_text(json.dumps(s))
        _assert_fails("both_inf_loss", lambda: v32.compare_arms(r6, c6, "n6", 4, 4, 2, 2, 2, 1, 4))

        # Neg 7: +0.0 vs -0.0 in weights
        r7, c7 = base / "r_pos_zero", base / "c_neg_zero"
        _make_mock_arm(r7, world=4, shard_world=4)
        _make_mock_arm(c7, world=4, shard_world=2)
        w = torch.load(r7 / "weights_step1.pt", weights_only=False)
        w_pos = copy.deepcopy(w); w_pos["w_adam"].fill_(0.0)
        w_neg = copy.deepcopy(w); w_neg["w_adam"].fill_(-0.0)
        torch.save(w_pos, r7 / "weights_step1.pt")
        torch.save(w_neg, c7 / "weights_step1.pt")
        fp_pos = {k: v8._tensor_fingerprint(v) for k, v in w_pos.items()}
        fp_neg = {k: v8._tensor_fingerprint(v) for k, v in w_neg.items()}
        for r in range(4):
            (r7 / f"weight_fp_step1_rank{r}.json").write_text(json.dumps(fp_pos, sort_keys=True))
            (c7 / f"weight_fp_step1_rank{r}.json").write_text(json.dumps(fp_neg, sort_keys=True))
        _assert_fails("pos_vs_neg_zero", lambda: v32.compare_arms(r7, c7, "n7", 4, 4, 2, 2, 2, 1, 4))

        # Neg 8: Tampered c_sum vs summary_rank0
        c8 = base / "c_bad_csum"
        _make_mock_arm(c8, world=4, shard_world=2)
        s = json.loads((c8 / "summary.json").read_text())
        s["losses"] = [1.234, 5.678]
        (c8 / "summary.json").write_text(json.dumps(s))
        _assert_fails("bad_csum", lambda: v32.compare_arms(ref, c8, "n8", 4, 4, 2, 2, 2, 1, 4))

        # Neg 9: verify_8gpu_dist --world 0 rejected
        _assert_fails("world_zero", lambda: v8.compare_arms(ref, ref, "n9", world=0, expected_weight_tensors=2, expected_opt_state_pids=2))

        # Neg 10: weights_step1.pt tampered without updating fingerprint JSON
        c10 = base / "c_pt_fp_mismatch"
        _make_mock_arm(c10, world=4, shard_world=4)
        w10 = torch.load(c10 / "weights_step1.pt", weights_only=False)
        w10["w_adam"][0, 0] = 999.0
        torch.save(w10, c10 / "weights_step1.pt")
        _assert_fails("pt_vs_fp_mismatch", lambda: v8.compare_arms(ref, c10, "n10", world=4, expected_weight_tensors=2, expected_opt_state_pids=2))

        # 2. Real trainer streaming comparator positive + negative tests (incl. NumPy RNG ndarray!)
        tr_ref = base / "tr_ref"
        tr_cand = base / "tr_cand"
        tr_res = base / "tr_res"
        _make_mock_train_run(tr_ref, world=4, shard_world=4, step=6, speedups="", np_seed=7, with_resume=False)
        _make_mock_train_run(tr_cand, world=4, shard_world=2, step=6, speedups="exact", np_seed=7, with_resume=False)
        _make_mock_train_run(tr_res, world=4, shard_world=2, step=6, speedups="exact", np_seed=7, with_resume=True)

        # Positive cross-layout (includes NumPy 624-element uint32 ndarray RNG!)
        _check(
            vtr.compare_runs(tr_ref, tr_cand, "tr_cross_pos", world=4, step=6,
                             expect_ref_shard_world=4, expect_cand_shard_world=2,
                             expected_weight_tensors=2, expected_adamw=1, expected_moments=4,
                             expect_cand_speedups="exact"),
            "real trainer cross-layout positive failed!",
        )
        # Positive same-layout resume
        _check(
            vtr.compare_runs(tr_cand, tr_res, "tr_resume_pos", world=4, step=6,
                             expect_ref_shard_world=2, expect_cand_shard_world=2,
                             expected_weight_tensors=2, expected_adamw=1, expected_moments=4,
                             expect_cand_speedups="exact", expect_cand_resume=True),
            "real trainer resume positive failed!",
        )
        # Neg 11: Mutated NumPy RNG ndarray on rank 2 must fail!
        tr_bad_rng = base / "tr_bad_rng"
        _make_mock_train_run(tr_bad_rng, world=4, shard_world=2, step=6, speedups="exact", np_seed=99, with_resume=True)
        _assert_fails(
            "train_real_numpy_rng_mismatch",
            lambda: vtr.compare_runs(tr_cand, tr_bad_rng, "n11", 4, 6, 2, 2, 2, 1, 4, expect_cand_resume=True),
        )
        # Neg 12: Missing resume_*.json when expect_cand_resume=True must fail!
        _assert_fails(
            "train_real_missing_resume_json",
            lambda: vtr.compare_runs(tr_cand, tr_cand, "n12", 4, 6, 2, 2, 2, 1, 4, expect_cand_resume=True),
        )
        # Neg 13: Duplicate train step in metrics.jsonl must fail!
        tr_dup = base / "tr_dup"
        _make_mock_train_run(tr_dup, world=4, shard_world=2, step=6, speedups="exact", np_seed=7)
        ml = (tr_dup / "metrics.jsonl").read_text()
        (tr_dup / "metrics.jsonl").write_text(ml + ml.splitlines()[0] + "\n")
        _assert_fails(
            "train_real_duplicate_step",
            lambda: vtr.compare_runs(tr_ref, tr_dup, "n13", 4, 6, 4, 2, 2, 1, 4),
        )

    print("ALL_13_GATE0_NEGATIVE_AND_NUMPY_RNG_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    run_all_tests()
