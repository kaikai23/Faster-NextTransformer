# Rerun Environment & Reproduction Prerequisites

## Software Stack (Measured on 4 × 8 NVIDIA H100 80GB HBM3)

| Component | Exact Version / Revision |
|---|---|
| Base container image | `pytorch:25.06-py3` (Ubuntu Linux x86_64) |
| Python | `3.10.19` |
| PyTorch | `2.9.1+cu128` (CUDA build `12.8`) |
| Triton | `3.5.1` |
| FlashAttention-3 (`kernels-community/flash-attn3`) | HF Hub ref `v1`, commit **`acb0f42e6901d3e9effa8a83bd32bc2bf0cfdfc2`** (variant `torch29-cxx11-cu128-x86_64-linux`, `_flash_attn3_cuda_2d990fe.abi3.so`, CUDA archs `8.0, 9.0a`) |
| `kernels` | `0.17.2` |
| `fla` | `0.5.2` |
| `numpy` | `2.2.6` |
| `pyarrow` | `21.0.0` |
| `huggingface_hub` | `1.26.0` |
| `tiktoken` / `rustbpe` | `0.12.0` / installed |
| `pytest` | `8.4.2` |

## Required Workspace Layout (`$ASSETS` and `$WS`)

1. **Site config**: Copy [`site.rba.example.json`](site.rba.example.json) to `$ASSETS/site.rba.json` and fill in your local paths for `runtime_dir`, `venv_dir`, `resources`, `upstream_base_dir`, and `data_dir` (ClimbMix Parquet shards).
2. **FA3 kernel cache**: Place `kernels-community/flash-attn3` at revision `acb0f42e6901d3e9effa8a83bd32bc2bf0cfdfc2` under `$ASSETS/kernels/flash-attn3` (and Hugging Face cache under `$ASSETS/huggingface`).
3. **Reference & candidate trees**:
   - `$WS/targets/reference`: clean checkout of `Interactive-Active-AI/NextTransformer` at `f3a5e81615a3213e2bd382ce7bd84d34cf254914` (`tree_digest = b5f78c73a36033d1fdb7eccca7363ac269385c316d949f7e55c5e3c5316304ee`).
   - `$WS/NextTransformer`: clean checkout of `e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be` (`tree_digest = 2cc64d8d9df121916ecea4c3d44ac65de0ab743125550e13b7d549f46138ec3b`).
4. **Frozen binary reference recordings (44 MB total)**: Download the 4 `.pt` files and `ref_pt.sha256` from Release [`judge-ref-records-v1`](https://github.com/kaikai23/Faster-NextTransformer/releases/tag/judge-ref-records-v1) into `$WS/bench/records/ref/` and verify with `sha256sum -c ref_pt.sha256`:
   ```bash
   (
     cd "$WS/bench/records/ref"
     for f in dense_s4_r0.r0.s0.pt dense_s4_r0.r0.s1.pt dense_s4_r1.r0.s0.pt dense_s4_r1.r0.s1.pt ref_pt.sha256; do
       curl -fL "https://github.com/kaikai23/Faster-NextTransformer/releases/download/judge-ref-records-v1/$f" -o "$f"
     done
     sha256sum -c ref_pt.sha256
   )
   ```
5. **Re-freezing `task/timing_ref.json` on other clusters**:
   - The committed `rba/task/timing_ref.json` (`0.460731 s/iter`, `evaluator_sha256 = 07465bfa…`) was measured on our 4 × 8 H100 cluster and is checked by `bench.py` against a `±8%` `frozen_band` during `check --final`.
   - When reproducing on a **different cluster, interconnect, or GPU SKU**, re-freeze the timing baseline for your hardware first (on all 4 nodes):
     ```bash
     export ASSETS=/path/to/assets
     python3 bench/bench.py baseline --freeze --out runs/baseline
     ```
   - To re-run the full formulation acceptance suite from scratch (1–2 GPUs), run [`acceptance.py`](acceptance.py):
     ```bash
     export ASSETS=/path/to/assets
     python3 rba/reproduce/acceptance.py --ws "$WS" --out "$WS/runs/acceptance"
     ```
