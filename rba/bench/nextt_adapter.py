"""Numerics adapter for NextTransformer dense_full (--speedups exact, 32-GPU 4-share data layout).

Builds the real dense_full model, Muon+AdamW optimizer (ExperimentOptimizer), BestFitStream and
exact speedups from the tree under test, executes the tree's own `if args.speedups:` setup block
from nexttransformer/train.py, and runs real training steps in deterministic mode so that
numerics/record.py captures every loss, gradient, parameter delta, optimizer state, buffer, RNG
fingerprint, and data-stream cursor/buffer invariant.

Deterministic mode: FA3 backward is nondeterministic, so this adapter routes attention to
PyTorch deterministic SDPA (`flash_attention._override_impl = 'sdpa'`, flash SDP disabled,
`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) for both
reference and candidate alike, matching NextTransformer's `--deterministic-attention` flag.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from numerics.adapter import Adapter, Objects


def _tensor_sha256(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def _stream_state_invariants(stream):
    sd = stream.state_dict()
    buf = sd["buffer"]
    if isinstance(buf, dict):
        tok_sha = _tensor_sha256(buf["tokens"])
        len_sha = _tensor_sha256(buf["lengths"])
    else:
        tok_sha = hashlib.sha256(json.dumps(buf).encode()).hexdigest()
        len_sha = tok_sha
    return {
        "stream_rows": int(sd["rows"]),
        "stream_cursor": json.dumps(sd["cursor"], sort_keys=True),
        "stream_buffer_tokens_sha256": tok_sha,
        "stream_buffer_lengths_sha256": len_sha,
    }


def _extract_speedups_setup_ast(train_py_path):
    """Extract the `if args.speedups:` statement from nexttransformer/train.py:main()."""
    source = Path(train_py_path).read_text()
    mod = ast.parse(source, filename=str(train_py_path))
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            for stmt in node.body:
                if (isinstance(stmt, ast.If)
                        and isinstance(stmt.test, ast.Attribute)
                        and isinstance(stmt.test.value, ast.Name)
                        and stmt.test.value.id == "args"
                        and stmt.test.attr == "speedups"):
                    wrapper = ast.Module(body=[stmt], type_ignores=[])
                    ast.fix_missing_locations(wrapper)
                    return compile(wrapper, str(train_py_path), "exec")
    raise RuntimeError(f"Could not find `if args.speedups:` block in {train_py_path}:main()")


class NextTAdapter(Adapter):
    name = "nexttransformer_dense_full"

    def __init__(self, tree, resources, data_dir, config_rel="configs/baseline/dense_full.json",
                 speedups="exact", micro_batch=16):
        self.tree = Path(tree).resolve()
        self.resources = Path(resources).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.config_rel = config_rel
        self.speedups_spec = speedups
        self.default_micro_batch = int(micro_batch)
        self.case = {}
        self._last_invariants = {}
        self.model = None
        self.optimizer = None
        self.stream = None
        self.train_mod = None
        self.train_config = None
        self.config = None
        self.device = None
        self.tokenizer = None
        self.stream_rank = 0
        self.stream_world = 8
        self.shares = 4
        self.share = 0
        self.micro_batch = self.default_micro_batch
        self.accumulation = 1
        self.stream_rows = 64
        self.global_rows = 512
        self.sim_world = 32
        self.sim_rank = 0

    def configure(self, case):
        self.case = dict(case)
        self.sim_world = int(case.get("sim_world", 32))
        self.sim_rank = int(case.get("sim_rank", 0))
        self.micro_batch = int(case.get("micro_batch", self.default_micro_batch))

    def build(self, seed, golden=False):
        if str(self.tree) not in sys.path:
            sys.path.insert(0, str(self.tree))

        # Deterministic attention routing (matches train.py --deterministic-attention)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ["NANOCHAT_BASE_DIR"] = str(self.resources)
        os.environ["NEXTTRANSFORMER_RESOURCES"] = str(self.resources)
        os.environ["NEXTTRANSFORMER_DATA_DIR"] = str(self.data_dir)
        os.environ["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
        os.environ.pop("LOCAL_KERNELS", None)

        from nanochat import flash_attention
        flash_attention._override_impl = "sdpa"
        flash_attention.USE_FA3 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.use_deterministic_algorithms(True)

        import nexttransformer.train as train_mod
        from nexttransformer.models.lm import build_model
        from nexttransformer.models.native.config import NativeTrainConfig
        from nexttransformer.native.optimizer import set_schedule
        from nexttransformer.protocol.admission import admit_config, data_layout
        from nexttransformer.protocol.spec import Protocol
        from nexttransformer.runtime.data import BestFitStream
        from nexttransformer.training.optimizer import build_optimizer
        from nanochat.tokenizer import RustBPETokenizer

        self.train_mod = train_mod
        self.set_schedule = set_schedule
        self.BestFitStream = BestFitStream

        p = Protocol()
        self.train_config = NativeTrainConfig()
        p.validate_train_config(self.train_config)
        self.config, _ = admit_config(self.tree / self.config_rel)
        self.device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)

        self.stream_rank, self.stream_world, self.shares = data_layout(self.sim_rank, self.sim_world)
        self.share = self.sim_rank % self.shares
        self.accumulation, rest = divmod(p.accumulation(self.micro_batch, self.stream_world), self.shares)
        if rest:
            raise ValueError("micro_batch does not divide rank share")
        self.stream_rows = self.shares * self.accumulation * self.micro_batch
        self.global_rows = p.global_batch_tokens // self.config.sequence_len

        self.tokenizer = RustBPETokenizer.from_directory(self.resources / "tokenizer")
        stream = BestFitStream(
            self.data_dir, self.tokenizer, "train",
            self.stream_rank, self.stream_world, self.config.sequence_len,
        )

        # Execute the candidate tree's own `if args.speedups:` setup block from train.py:main().
        args = SimpleNamespace(
            speedups=self.speedups_spec,
            micro_batch=self.micro_batch,
            eval_batch=self.micro_batch,
            sparse_backend="reference",
            deterministic_attention=True,
            formal=True,
        )
        setup_code = _extract_speedups_setup_ast(self.tree / "nexttransformer" / "train.py")
        ns = {
            "args": args,
            "stream": stream,
            "shares": self.shares,
            "rank": self.sim_rank,
            "world": self.sim_world,
            "stream_rank": self.stream_rank,
            "stream_world": self.stream_world,
            "stream_rows": self.stream_rows,
            "accumulation": self.accumulation,
            "device": self.device,
            "config": self.config,
            "train_config": self.train_config,
            "p": p,
        }
        exec(setup_code, train_mod.__dict__, ns)
        self.stream = ns["stream"]

        self.model = build_model(self.config, self.device, seed=seed)
        self.model.set_sparse_backend("reference")
        self.model.set_training_stage(0)
        self.model.train()
        self.optimizer = build_optimizer(self.model, self.train_config)
        self._last_invariants = {
            "sim_world": self.sim_world,
            "sim_rank": self.sim_rank,
            "shares": self.shares,
            "share": self.share,
            "micro_batch": self.micro_batch,
            "accumulation": self.accumulation,
        }

    def objects(self):
        return Objects(
            models={"model": self.model},
            optimizers={"opt": self.optimizer},
            sync={"model": "replicated"},
            count_forwards=True,
        )

    def save_state(self, path):
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "stream": self.stream.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        torch.save(state, path)

    def load_state(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.stream.load_state_dict(state["stream"])
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def batch(self, step, rank):
        # The candidate's own stream + share_batches produces each step's batch inside step()
        # so that prefetching / batch sharing are exercised identically to real training.
        return {"step": step}

    def step(self, step, batch):
        self.model.set_step(step)
        self.optimizer.zero_grad(set_to_none=True)
        lr = self.set_schedule(self.optimizer, step, self.train_config)
        batches = self.train_mod.share_batches(
            self.stream, self.micro_batch, self.stream_rows, self.share, self.shares, self.device,
        )
        batch_hashes = []
        total_loss = None
        for micro in range(self.accumulation):
            x, y = next(batches)
            batch_hashes.append((_tensor_sha256(x), _tensor_sha256(y)))
            self.model.set_row_offset(
                step * self.global_rows + self.sim_rank * (self.global_rows // self.sim_world)
                + micro * self.micro_batch
            )
            loss = self.model(x, y)
            (loss / self.accumulation).backward()
            total_loss = loss.detach() if total_loss is None else total_loss + loss.detach()
        if next(batches, None) is not None:
            raise RuntimeError("micro batches do not cover the stream's rows")

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), float("inf"), error_if_nonfinite=True,
        )
        self.optimizer.step()

        inv = {
            "sim_world": self.sim_world,
            "sim_rank": self.sim_rank,
            "shares": self.shares,
            "share": self.share,
            "lr_multiplier": round(float(lr), 12),
            "batch_hashes": json.dumps(batch_hashes),
        }
        inv.update(_stream_state_invariants(self.stream))

        # On the final step of the case, verify checkpoint cursor round-trip on a fresh BestFitStream.
        if step == int(self.case.get("steps", 2)) - 1:
            shadow = self.BestFitStream(
                self.data_dir, self.tokenizer, "train",
                self.stream_rank, self.stream_world, self.config.sequence_len,
            )
            shadow.load_state_dict(self.stream.state_dict())
            next_x, next_y = shadow.batch(1, torch.device("cpu"))
            inv["resume_next_x_sha256"] = _tensor_sha256(next_x)
            inv["resume_next_y_sha256"] = _tensor_sha256(next_y)

        self._last_invariants = inv
        return {"loss": (total_loss / self.accumulation).detach(), "grad_norm": grad_norm.detach()}

    def phases(self):
        return ["train"]

    def set_phase(self, phase, step):
        if phase != "train":
            raise ValueError(f"unknown phase: {phase}")

    def invariants(self):
        return dict(self._last_invariants)
