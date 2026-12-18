"""Frozen NextTransformer 32-GPU dense_full recipe and metrics parser.

Workload: configs/baseline/dense_full.json with --speedups exact, micro-batch 16,
eval-batch 16, 4 nodes x 8 H100 80GB (32 GPUs, 1,048,576 tokens per optimizer update,
accumulation = 1, shares = 4).
"""
import json
from pathlib import Path

CONFIG_REL = "configs/baseline/dense_full.json"
SPEEDUPS = "exact"
MICRO_BATCH = 16
EVAL_BATCH = 16
SEED = 42
WORLD_SIZE = 32

# Files that define the scientific protocol, model math, optimizer and evaluation and must stay byte-identical
# to the upstream reference in Gate 0.
IMMUTABLE_FILES = [
    "configs/baseline/dense_full.json",
    "nexttransformer/protocol/spec.py",
    "nexttransformer/protocol/compute.py",
    "nexttransformer/protocol/fingerprint.py",
    "nexttransformer/models/backbone.py",
    "nexttransformer/models/lm.py",
    "nexttransformer/training/optimizer.py",
    "nexttransformer/evaluation/formal.py",
    "nexttransformer/evaluation/metrics.py",
]

# Functions inside nexttransformer/train.py whose AST must match the reference.
IMMUTABLE_TRAIN_FUNCS = [
    "parse",
    "stage_cost",
    "gate_boundary",
    "software_identity",
    "peak_flops",
    "checkpoints",
    "prepare_output",
    "prune_rolling",
    "start_tracker",
]

# Top-level definitions inside nexttransformer/protocol/admission.py whose AST must match the reference.
IMMUTABLE_ADMISSION_DEFS = [
    "review_config",
    "source_matches",
    "admit_config",
    "events_at",
    "data_layout",
    "BudgetState",
]


def train_argv(tree, output_dir, site_config, resources, data_dir, total_steps, *,
               micro_batch=MICRO_BATCH, eval_batch=EVAL_BATCH, speedups=SPEEDUPS,
               smoke_accumulation=0, deterministic_attention=False):
    """Build CLI arguments for `python -m nexttransformer.train` matching the frozen formal recipe."""
    argv = [
        "--config", str(Path(tree) / CONFIG_REL),
        "--site-config", str(site_config),
        "--resources", str(resources),
        "--data-dir", str(data_dir),
        "--output", str(output_dir),
        "--resume", "never",
        "--micro-batch", str(micro_batch),
        "--eval-batch", str(eval_batch),
        "--smoke-steps", str(total_steps),
        "--rolling-every", str(total_steps + 100),
        "--log-every", "1",
        "--wandb-mode", "disabled",
    ]
    if speedups:
        argv += ["--speedups", speedups]
    if smoke_accumulation:
        argv += ["--smoke-accumulation", str(smoke_accumulation)]
    if deterministic_attention:
        argv.append("--deterministic-attention")
    return argv


def parse_timing_metrics(output_dir, warmup, window, repeats):
    """Parse steady-state timing windows from NextTransformer's own metrics.jsonl and provenance.json."""
    out = Path(output_dir)
    metrics_path = out / "metrics.jsonl"
    prov_path = out / "provenance.json"
    if not metrics_path.exists() or not prov_path.exists():
        return {"status": "ERROR", "reason": f"missing metrics.jsonl or provenance.json in {out}"}

    prov = json.loads(prov_path.read_text())
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    train_rows = sorted(
        (r for r in rows if r.get("event") == "train"),
        key=lambda r: int(r["step"]),
    )
    need = warmup + window * repeats
    if len(train_rows) < need:
        return {"status": "ERROR", "reason": f"only {len(train_rows)} train steps recorded, need {need}"}

    expected_steps = list(range(1, need + 1))
    actual_steps = [int(r["step"]) for r in train_rows[:need]]
    if actual_steps != expected_steps:
        return {"status": "ERROR", "reason": f"unexpected step sequence: {actual_steps[:10]}..."}

    windows = []
    measured_rows = []
    for w in range(repeats):
        start = warmup + w * window
        end = start + window
        chunk = train_rows[start:end]
        measured_rows.extend(chunk)
        w_s = sum(float(r["step_seconds"]) for r in chunk)
        windows.append(round(w_s, 6))

    total_s = round(sum(windows), 6)
    s_per_iter = round(total_s / (window * repeats), 6)
    mean_data_s = round(sum(float(r.get("data_seconds", 0.0)) for r in measured_rows) / len(measured_rows), 6)
    mean_opt_s = round(sum(float(r.get("optimizer_seconds", 0.0)) for r in measured_rows) / len(measured_rows), 6)
    mean_tps = round(sum(float(r.get("tokens_per_second", 0.0)) for r in measured_rows) / len(measured_rows), 1)
    mean_mfu = round(sum(float(r.get("mfu_theory") or 0.0) for r in measured_rows) / len(measured_rows), 6)
    peak_gib = round(max(int(r.get("peak_memory_bytes", 0)) for r in train_rows[:need]) / (1024 ** 3), 2)
    step_times = [round(float(r["step_seconds"]), 6) for r in train_rows[:need]]
    data_times = [round(float(r.get("data_seconds", 0.0)), 6) for r in train_rows[:need]]
    losses = [round(float(r["loss"]), 6) for r in train_rows[:need]]

    sw = prov.get("software", {})
    fingerprint = {
        "world_size": prov.get("world_size"),
        "device": prov.get("device"),
        "compute_dtype": prov.get("compute_dtype"),
        "micro_batch": prov.get("micro_batch"),
        "accumulation": prov.get("accumulation"),
        "eval_batch": prov.get("eval_batch"),
        "model_hash": prov.get("model_hash"),
        "protocol_hash": prov.get("protocol_hash"),
        "data_manifest_sha256": prov.get("data_manifest_sha256"),
        "tokenizer_sha256": prov.get("tokenizer_sha256"),
        "torch": sw.get("torch"),
        "cuda": sw.get("cuda"),
        "native_attention": sw.get("native_attention"),
        "speedups": sw.get("speedups"),
        "timing": {"warmup": warmup, "window": window, "repeats": repeats},
    }

    return {
        "status": "ok",
        "windows_s": windows,
        "total_s": total_s,
        "s_per_iteration": s_per_iter,
        "mean_data_s": mean_data_s,
        "mean_optimizer_s": mean_opt_s,
        "mean_tokens_per_second": mean_tps,
        "mean_mfu_theory": mean_mfu,
        "peak_memory_allocated_gib": peak_gib,
        "step_seconds": step_times,
        "data_seconds": data_times,
        "losses": losses,
        "fingerprint": fingerprint,
    }
