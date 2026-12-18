#!/usr/bin/env python3
"""Formulation acceptance test suite for nexttransformer-32gpu judge (runs on 1-2 GPUs).

Verifies:
  1. `bench.py freeze-numerics`: reference bitwise self-repeatability (Tier N0) + `numerics selftest`.
  2. Acceptance (a): unmodified reference passes `check --quick` as bitwise N0 PASS.
  3. Acceptance (b): tampered immutable file (`nexttransformer/models/backbone.py`) -> ERROR.
  4. Acceptance (c): semantic mutation (dropping backward/altering batches) -> INCORRECT.
  5. Writes `task/formulation.json` (with input hashes & evaluator_sha256) and `judge.sha256`
     after baseline timing is frozen (or on `--write-manifest`).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run_bench(ws, py, args):
    cmd = [str(py), str(ws / "bench" / "bench.py"), *args]
    r = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True)
    print(f"$ {' '.join(args)} -> rc={r.returncode}")
    if r.stdout.strip():
        print("  stdout:", r.stdout.strip()[-600:])
    if r.stderr.strip():
        print("  stderr:", r.stderr.strip()[-600:])
    return r


def write_frozen_manifests(ws, assets):
    sys.path.insert(0, str(ws / "bench"))
    import bench as bench_mod
    ev_sha = bench_mod.evaluator_sha256()
    ref_tree = ws / "targets" / "reference"
    form = {
        "task": "nexttransformer-32gpu",
        "reference_commit": bench_mod.CFG["reference_commit"],
        "reference_source_digest": bench_mod.tree_digest(ref_tree),
        "evaluator_sha256": ev_sha,
        "inputs": {
            "native_manifest": {
                "path": "$ASSETS/resources/native_manifest.json",
                "kind": "sha256",
                "digest": sha256_file(Path(assets) / "resources" / "native_manifest.json"),
            },
            "tokenizer": {
                "path": "$ASSETS/resources/tokenizer/tokenizer.pkl",
                "kind": "sha256",
                "digest": sha256_file(Path(assets) / "resources" / "tokenizer" / "tokenizer.pkl"),
            },
            "token_bytes": {
                "path": "$ASSETS/resources/tokenizer/token_bytes.pt",
                "kind": "sha256",
                "digest": sha256_file(Path(assets) / "resources" / "tokenizer" / "token_bytes.pt"),
            },
            "shard_00000": {
                "path": "$ASSETS/data/shard_00000.parquet",
                "kind": "sha256",
                "digest": sha256_file(Path(assets) / "data" / "shard_00000.parquet"),
            },
            "shard_06542": {
                "path": "$ASSETS/data/shard_06542.parquet",
                "kind": "sha256",
                "digest": sha256_file(Path(assets) / "data" / "shard_06542.parquet"),
            },
        },
    }
    task_dir = ws / "task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "formulation.json").write_text(json.dumps(form, indent=2) + "\n")

    # Write judge.sha256 listing every frozen judge file under ws/
    lines = []
    manifest_files = []
    manifest_files += sorted(p for p in (ws / "numerics").rglob("*.py") if "__pycache__" not in p.parts)
    manifest_files += sorted(
        p for p in (ws / "bench").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
        and p.suffix in (".py", ".json", ".yaml") and "ref" not in p.parts
    )
    manifest_files += sorted(p for p in (ws / "bench" / "records").rglob("*.json"))
    manifest_files += sorted(
        p for p in task_dir.rglob("*")
        if p.is_file() and p.name != "final-evaluation"
    )
    seen = set()
    for p in manifest_files:
        rel = p.relative_to(ws).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        lines.append(f"{sha256_file(p)}  {rel}")
    (ws / "judge.sha256").write_text("\n".join(lines) + "\n")
    print(f"WROTE task/formulation.json and judge.sha256 ({len(lines)} files), evaluator_sha256={ev_sha}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ws", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--write-manifest-only", action="store_true")
    a = p.parse_args()

    ws = a.ws.resolve()
    assets = Path(os.environ["ASSETS"]).resolve()
    py = assets / "venv" / "bin" / "python"
    a.out.mkdir(parents=True, exist_ok=True)

    if a.write_manifest_only:
        write_frozen_manifests(ws, assets)
        return

    print("=== 1. Freeze numerics reference & selftest ===")
    r = run_bench(ws, py, ["freeze-numerics", "--out", str(a.out / "freeze_numerics")])
    assert r.returncode == 0, "freeze-numerics failed"

    print("=== 2. Acceptance (a): unmodified reference -> bitwise PASS (N0) ===")
    ref = ws / "targets" / "reference"
    out_a = a.out / "acc_a_unmodified"
    r = run_bench(ws, py, ["check", "--quick", "--tree", str(ref), "--out", str(out_a)])
    chk_a = json.loads((out_a / "check.json").read_text())
    assert chk_a["status"] == "PASS" and chk_a["correctness"]["measured_tier"] == "N0", f"acc(a) failed: {chk_a}"
    print("ACCEPTANCE (a) PASSED:", chk_a["status"], chk_a["correctness"]["measured_tier"])

    with tempfile.TemporaryDirectory(prefix="nextt-acc-") as tmp:
        tmp = Path(tmp)

        print("=== 3. Acceptance (b): tampered immutable file -> ERROR ===")
        tree_b = tmp / "tree_b"
        shutil.copytree(ref, tree_b, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        bb = tree_b / "nexttransformer" / "models" / "backbone.py"
        bb.write_text(bb.read_text() + "\n# tampered\n")
        out_b = a.out / "acc_b_tampered"
        run_bench(ws, py, ["check", "--quick", "--tree", str(tree_b), "--out", str(out_b)])
        chk_b = json.loads((out_b / "check.json").read_text())
        assert chk_b["status"] == "ERROR", f"acc(b) expected ERROR, got: {chk_b}"
        print("ACCEPTANCE (b) PASSED:", chk_b["status"], chk_b["correctness"].get("diffs"))

        print("=== 4. Acceptance (c): semantic data mutation -> INCORRECT ===")
        tree_c = tmp / "tree_c"
        shutil.copytree(ref, tree_c, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        adm = tree_c / "nexttransformer" / "protocol" / "admission.py"
        orig_adm = adm.read_text()
        assert "if share:stream.batch(share*own,cpu)" in orig_adm
        adm.write_text(orig_adm.replace(
            "if share:stream.batch(share*own,cpu)",
            "if share:stream.batch(max(share*own-1,0),cpu)",
        ))
        out_c = a.out / "acc_c_semantic"
        run_bench(ws, py, ["check", "--quick", "--tree", str(tree_c), "--out", str(out_c)])
        chk_c = json.loads((out_c / "check.json").read_text())
        assert chk_c["status"] == "INCORRECT", f"acc(c) expected INCORRECT, got: {chk_c}"
        print("ACCEPTANCE (c) PASSED:", chk_c["status"], chk_c["correctness"].get("verdict"))

    write_frozen_manifests(ws, assets)
    print("=== ALL FORMULATION ACCEPTANCE CHECKS PASSED ===")


if __name__ == "__main__":
    main()
