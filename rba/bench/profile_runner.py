"""Profile wrapper around nexttransformer.train for `bench.py profile`.

Runs the real `nexttransformer.train` entry point under `torch.profiler` on rank 0 for
`--profile-iters` optimizer steps after `--profile-warmup` steps, exports the Chrome trace
and a JSON kernel/CPU-op summary, and never alters training semantics.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.profiler import ProfilerActivity, profile, schedule


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--tree", required=True)
    p.add_argument("--profile-out", required=True)
    p.add_argument("--profile-warmup", type=int, default=5)
    p.add_argument("--profile-iters", type=int, default=5)
    args, train_argv = p.parse_known_args()

    tree = str(Path(args.tree).resolve())
    if tree not in sys.path:
        sys.path.insert(0, tree)

    rank = int(os.environ.get("RANK", "0"))
    out_dir = Path(args.profile_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import nexttransformer.train as train_mod

    if rank != 0:
        train_mod.main(train_argv)
        return

    # Hook optimizer.step() on rank 0 so torch.profiler steps once per optimizer update
    # without modifying any file in the candidate tree.
    orig_build_opt = train_mod.build_optimizer
    prof_holder = {}

    def hooked_build_optimizer(model, train_config):
        opt = orig_build_opt(model, train_config)
        orig_step = opt.step

        def stepped(*a, **kw):
            res = orig_step(*a, **kw)
            pr = prof_holder.get("prof")
            if pr is not None:
                pr.step()
            return res

        opt.step = stepped
        return opt

    train_mod.build_optimizer = hooked_build_optimizer
    trace_path = out_dir / "timing_profile.trace.json"
    summary_path = out_dir / "timing_profile.torchprof.json"

    def on_trace_ready(pr):
        pr.export_chrome_trace(str(trace_path))
        events = pr.key_averages()
        kernels = []
        cpu_ops = []
        total_cuda_us = 0.0
        for ev in events:
            self_cuda = float(getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)))
            self_cpu = float(getattr(ev, "self_cpu_time_total", 0.0))
            if self_cuda > 0:
                total_cuda_us += self_cuda
                kernels.append({
                    "name": ev.key,
                    "total_ms": round(self_cuda / 1000.0, 3),
                    "calls": int(ev.count),
                })
            if self_cpu > 0:
                cpu_ops.append({
                    "name": ev.key,
                    "self_cpu_ms": round(self_cpu / 1000.0, 3),
                    "calls": int(ev.count),
                })
        kernels.sort(key=lambda x: -x["total_ms"])
        cpu_ops.sort(key=lambda x: -x["self_cpu_ms"])
        total_ms = max(total_cuda_us / 1000.0, 1e-6)
        for k in kernels:
            k["share_of_kernel_time"] = f"{k['total_ms'] / total_ms * 100:.1f}%"
        summary = {
            "iterations": args.profile_iters,
            "warmup": args.profile_warmup,
            "kernel_time_s": round(total_ms / 1000.0, 4),
            "kernels": kernels[:60],
            "cpu_ops_self_time": cpu_ops[:30],
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=max(args.profile_warmup - 1, 0), warmup=1, active=args.profile_iters, repeat=1),
        on_trace_ready=on_trace_ready,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    )
    prof_holder["prof"] = prof
    with prof:
        train_mod.main(train_argv)


if __name__ == "__main__":
    main()
