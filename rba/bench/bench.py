"""Frozen RBA judge for NextTransformer 32-GPU dense_full (--formal --speedups exact).

Supports both single-node (e.g. 1-2 GPUs for Gate 0/2 quick checks) and multi-node SII PET
execution (`PET_NNODES=4`, `PET_NODE_RANK=0..3`, `PET_NPROC_PER_NODE=8`, `PET_MASTER_ADDR`,
`PET_MASTER_PORT`) via shared-filesystem barriers across nodes.

  python bench/bench.py check    --tree <dir> --out <dir> [--config <file>] [--quick] [--skip-timing]
  python bench/bench.py time     --tree <dir> --out <dir> [--config <file>]
  python bench/bench.py profile  --tree <dir> --out <dir> [--config <file>] [--iters 5]
  python bench/bench.py baseline --out <dir> [--freeze]
  python bench/bench.py freeze-numerics --out <dir>
"""
import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent                       # workspace


def _expand(value):
    """bench.json and task/formulation.json name machine paths through ${ASSETS}."""
    if isinstance(value, str) and '$' in value:
        out = os.path.expandvars(value)
        if '$' in out:
            raise SystemExit(f'{value}: set ASSETS (and any other variable it names) before running the bench')
        return out
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


CFG = _expand(json.loads((BENCH / 'bench.json').read_text()))
sys.path.insert(0, str(BENCH))
import recipe  # noqa: E402

LOCK = Path(CFG['gpu_lock'])
PY = Path(CFG['python'])
TORCHRUN = PY.parent / 'torchrun'
TIERS = ['N0', 'N1', 'N2', 'N3', 'N4', 'N5']
SCRATCH = Path(CFG.get('scratch', '/tmp'))
TIMEOUT = CFG['timeouts_s']
RESERVED = set(CFG['reserved_env'])
SIGNATURES = [(re.compile(x['regex']), x['reason']) for x in CFG.get('invalid_run_signatures', [])]
COST = {'gpu_seconds': 0.0, 'gpu_runs': 0}
TREE_SKIP = {'.git', '__pycache__', 'wandb', 'outputs', 'figures', '.agent-work', '.venv'}

NNODES = int(os.environ.get('PET_NNODES', os.environ.get('NNODES', '1')))
NODE_RANK = int(os.environ.get('PET_NODE_RANK', os.environ.get('NODE_RANK', '0')))
NPROC = int(os.environ.get('PET_NPROC_PER_NODE', os.environ.get('NPROC_PER_NODE', '0')))
MASTER_ADDR = os.environ.get('PET_MASTER_ADDR', os.environ.get('MASTER_ADDR', '127.0.0.1'))
MASTER_PORT = int(os.environ.get('PET_MASTER_PORT', os.environ.get('MASTER_PORT', '23456')))
_PORT_SEQ = [0]


def path(key):
    p = Path(_expand(key))
    return p if p.is_absolute() else (ROOT / p).resolve()


def log(msg):
    print(f'[bench n{NODE_RANK} {datetime.now():%H:%M:%S}] {msg}', flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def evaluator_sha256():
    """Joint hash of the frozen evaluator: numerics/, bench/ code and config, frozen records' manifests, task/."""
    files = sorted(p for p in (ROOT / 'numerics').rglob('*.py'))
    files += sorted(p for p in BENCH.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                    and p.suffix in ('.py', '.json', '.yaml') and 'ref' not in p.parts)
    files += sorted(p for p in (BENCH / 'records').rglob('*.json'))
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b'\0' + sha256_file(p).encode() + b'\n')
    return h.hexdigest()


def tree_digest(tree):
    h = hashlib.sha256()
    tree = Path(tree)
    for f in sorted(tree.rglob('*')):
        rel = f.relative_to(tree)
        if any(part in TREE_SKIP for part in rel.parts) or f.is_symlink() or not f.is_file():
            continue
        h.update(str(rel).encode() + b'\0' + sha256_file(f).encode() + b'\n')
    return h.hexdigest()


# ---------------------------------------------------------------- multi-node sync

def _barrier(sync_dir, tag, timeout=1800):
    if NNODES <= 1:
        return
    sync_dir = Path(sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    mine = sync_dir / f'{tag}.node{NODE_RANK}'
    mine.write_text(f'{socket.gethostname()}\n')
    t0 = time.time()
    while True:
        ready = sum(1 for r in range(NNODES) if (sync_dir / f'{tag}.node{r}').exists())
        if ready == NNODES:
            return
        if time.time() - t0 > timeout:
            raise SystemExit(f'node barrier {tag} timed out ({ready}/{NNODES} ready)')
        time.sleep(0.5)


def _broadcast_decision(sync_dir, tag, payload=None):
    if NNODES <= 1:
        return payload
    sync_dir = Path(sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    f = sync_dir / f'{tag}.decision.json'
    if NODE_RANK == 0:
        tmp = sync_dir / f'{tag}.decision.json.tmp'
        tmp.write_text(json.dumps(payload) + '\n')
        tmp.replace(f)
    _barrier(sync_dir, f'{tag}_bcast')
    return json.loads(f.read_text())


def _next_port():
    _PORT_SEQ[0] += 1
    if NNODES > 1:
        return MASTER_PORT + _PORT_SEQ[0]
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- GPU runs

class GpuLock:
    def __init__(self, what, timeout=8 * 3600):
        self.what, self.timeout = what, timeout

    def __enter__(self):
        self.f = open(LOCK, 'a+')
        t0, said = time.time(), False
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not said:
                    log(f'waiting for {LOCK} ({self.what})')
                    said = True
                if time.time() - t0 > self.timeout:
                    raise SystemExit(f'could not get {LOCK} within {self.timeout}s for {self.what}')
                time.sleep(5)
        self.t0 = time.time()
        return self

    def __exit__(self, *_):
        COST['gpu_seconds'] += (time.time() - self.t0) * max(visible_gpus(), 1) * NNODES
        COST['gpu_runs'] += 1
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def visible_gpus():
    if NPROC > 0:
        return NPROC
    q = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                       capture_output=True, text=True, timeout=30)
    if q.returncode != 0:
        return 0
    return len([x for x in q.stdout.strip().splitlines() if x.strip()])


def gpu_state():
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    if q.returncode != 0:
        return []
    out = []
    for line in q.stdout.strip().splitlines():
        idx, uid, mem, util = [x.strip() for x in line.split(',')]
        out.append({'index': int(idx), 'uuid': uid, 'memory_mib': int(mem), 'util': int(util)})
    return out


def wait_idle(what, patience=300):
    t0 = time.time()
    while True:
        state = gpu_state()
        busy = [g for g in state if g['memory_mib'] > 1024 or g['util'] > 10]
        if not busy:
            return state, None
        if time.time() - t0 > patience:
            return state, f'GPUs busy for {patience}s before {what}: {busy}'
        time.sleep(10)


def scratch_dir(prefix):
    free = shutil.disk_usage(SCRATCH).free / 2**30
    if free < CFG.get('min_scratch_free_gib', 20):
        raise SystemExit(f'{SCRATCH} has only {free:.1f} GiB free')
    return tempfile.TemporaryDirectory(prefix=prefix, dir=SCRATCH)


def cost():
    return {'gpu_hours': round(COST['gpu_seconds'] / 3600, 4), 'gpu_runs': COST['gpu_runs'],
            'method': f'GPU lock hold time x {max(visible_gpus(), 1) * NNODES} cards'}


def base_env(tmp, cand_env=None, pythonpath=None, enable_fa3=True):
    env = {k: v for k, v in os.environ.items() if k not in RESERVED and not k.startswith('NEXTT_BENCH')}
    env.update(cand_env or {})
    caches = Path(tmp) / f'caches_node{NODE_RANK}'
    env.update({
        'TMPDIR': str(tmp), 'TMP': str(tmp), 'TEMP': str(tmp),
        'TORCHINDUCTOR_CACHE_DIR': str(caches / 'inductor'),
        'TRITON_CACHE_DIR': str(caches / 'triton'),
        'CUDA_CACHE_PATH': str(caches / 'cuda'),
        'XDG_CACHE_HOME': str(caches / 'xdg'),
        'MPLCONFIGDIR': str(caches / 'mpl'),
        'HF_HOME': CFG['hf_home'],
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
        'UV_OFFLINE': '1',
        'WANDB_MODE': 'disabled',
        'PYTHONNOUSERSITE': '1',
        'PYTHONUNBUFFERED': '1',
        'FLA_DISABLE_BACKEND_DISPATCH': '1',
        'NCCL_DEBUG': 'WARN',
        'NANOCHAT_BASE_DIR': CFG['resources'],
        'NEXTTRANSFORMER_RESOURCES': CFG['resources'],
        'NEXTTRANSFORMER_DATA_DIR': CFG['data_dir'],
        'NEXTTRANSFORMER_SITE_CONFIG': CFG['site_config'],
        'PATH': f'{PY.parent}:{env.get("PATH", "/usr/local/bin:/usr/bin:/bin")}',
    })
    if enable_fa3 and CFG.get('fa3_kernel_dir') and Path(CFG['fa3_kernel_dir']).is_dir():
        fa3 = CFG['fa3_kernel_dir']
        env['LOCAL_KERNELS'] = f'kernels-community/flash-attn3={fa3}:varunneal/flash-attention-3={fa3}'
    else:
        env.pop('LOCAL_KERNELS', None)
    env.pop('PYTHONPATH', None)
    if pythonpath:
        env['PYTHONPATH'] = ':'.join(str(p) for p in pythonpath)
    for v in ('inductor', 'triton', 'cuda', 'xdg', 'mpl'):
        (caches / v).mkdir(parents=True, exist_ok=True)
    return env


def run_gpu(cmd, cwd, env, log_file, what, timeout):
    with GpuLock(what):
        before, problem = wait_idle(what)
        if problem:
            return {'status': 'INVALID', 'reason': problem, 'returncode': None, 'gpus_before': before}
        t0 = time.time()
        status = None
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, 'w') as lf:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc, status = None, 'TIMEOUT'
        wall = time.time() - t0
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        after, _ = wait_idle(f'{what} (after)', patience=60)
    res = {'status': status or 'ok', 'returncode': rc, 'wall_s': round(wall, 2),
           'gpus_before': before, 'gpus_after': after}
    if status == 'TIMEOUT':
        res['reason'] = f'{what} exceeded {timeout}s; see {Path(log_file).name}'
    return res


def signatures(log_file):
    hits, text = [], Path(log_file).read_text(errors='replace') if Path(log_file).exists() else ''
    for pattern, reason in SIGNATURES:
        m = pattern.search(text)
        if m:
            line = text[text.rfind('\n', 0, m.start()) + 1:text.find('\n', m.end())]
            hits.append({'reason': reason, 'line': line.strip()[:300]})
    return hits


def launch_torchrun(argv, port, nproc=None):
    nproc = nproc or visible_gpus()
    if NNODES > 1:
        return [str(PY), '-m', 'torch.distributed.run',
                f'--nnodes={NNODES}', f'--node-rank={NODE_RANK}',
                f'--master-addr={MASTER_ADDR}', f'--master-port={port}',
                f'--nproc-per-node={nproc}', *argv]
    return [str(PY), '-m', 'torch.distributed.run',
            '--standalone', '--nnodes=1', f'--nproc-per-node={nproc}', *argv]


# ---------------------------------------------------------------- inputs & materialization

def file_fingerprint(p, kind):
    if kind == 'sha256':
        return sha256_file(p)
    st = Path(p).stat()
    return f'{st.st_size}:{st.st_mtime_ns}'


def verify_inputs(when):
    form_path = ROOT / 'task' / 'formulation.json'
    if not form_path.exists():
        return {'when': when, 'ok': True, 'note': 'formulation.json not frozen yet'}
    form = json.loads(form_path.read_text())
    mismatches = []
    if form.get('evaluator_sha256') and form['evaluator_sha256'] != evaluator_sha256():
        mismatches.append({'item': 'evaluator_sha256', 'expected': form['evaluator_sha256'],
                           'actual': evaluator_sha256()})
    for name, spec in form.get('inputs', {}).items():
        p = Path(_expand(spec['path']))
        if not p.exists():
            mismatches.append({'item': name, 'reason': f'missing {p}'})
            continue
        got = file_fingerprint(p, spec['kind'])
        if got != spec['digest']:
            mismatches.append({'item': name, 'expected': spec['digest'], 'actual': got})
    return {'when': when, 'ok': not mismatches, 'mismatches': mismatches}


def materialize(src, dst):
    src, dst = Path(src).resolve(), Path(dst)
    for f in sorted(src.rglob('*')):
        rel = f.relative_to(src)
        if any(part in TREE_SKIP for part in rel.parts) or f.is_symlink() or not f.is_file():
            continue
        t = dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
    return dst


def check_reference():
    ref = ROOT / CFG['reference']
    if not ref.is_dir():
        raise SystemExit(f'reference missing: {ref}')
    r = subprocess.run(['git', '-C', str(ref), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip() != CFG['reference_commit']:
        raise SystemExit(f'reference HEAD {r.stdout.strip()} != pinned {CFG["reference_commit"]}')
    return ref


def candidate_environment(config_path):
    if not config_path:
        return {}
    raw = json.loads(Path(config_path).read_text())
    env = raw.get('environment', {})
    if not isinstance(env, dict):
        raise SystemExit('config environment must be a JSON object')
    bad = sorted(set(env) & RESERVED)
    if bad:
        raise SystemExit(f'candidate config tries to set reserved env vars: {bad}')
    return {str(k): str(v) for k, v in env.items()}


# ---------------------------------------------------------------- Gate 0: structure & data equivalence

def _ast_defs(py_path, names):
    mod = ast.parse(Path(py_path).read_text(), filename=str(py_path))
    found = {}
    for node in mod.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            found[node.name] = ast.dump(node, include_attributes=False)
        elif (isinstance(node, ast.If) and '__main__' in ast.dump(node.test) and '__main__' in names):
            found['__main__'] = ast.dump(node, include_attributes=False)
    return found


def _check_data_stream_equivalence(ref_tree, cand_tree, out_dir):
    """Run a fast subprocess verifying bitwise batch + state_dict + resume equivalence for shares in {1, 2, 4}."""
    script = r'''
import ast, hashlib, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import torch

ref_tree, cand_tree, resources, data_dir = sys.argv[1:5]

def tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def extract_speedups_if(train_py):
    mod = ast.parse(Path(train_py).read_text(), filename=str(train_py))
    for n in mod.body:
        if isinstance(n, ast.FunctionDef) and n.name == "main":
            for s in n.body:
                if (isinstance(s, ast.If) and isinstance(s.test, ast.Attribute)
                        and isinstance(s.test.value, ast.Name) and s.test.value.id == "args"
                        and s.test.attr == "speedups"):
                    return compile(ast.Module(body=[s], type_ignores=[]), str(train_py), "exec")
    raise RuntimeError("no `if args.speedups:` block in train.py:main()")

def run_tree(tree_path, apply_speedups):
    # Purge previously imported nexttransformer/nanochat modules for clean comparison
    for k in list(sys.modules):
        if k == "nexttransformer" or k.startswith("nexttransformer.") or k == "nanochat" or k.startswith("nanochat."):
            del sys.modules[k]
    sys.path.insert(0, tree_path)
    try:
        os.environ["NANOCHAT_BASE_DIR"] = resources
        os.environ["NEXTTRANSFORMER_RESOURCES"] = resources
        os.environ["NEXTTRANSFORMER_DATA_DIR"] = data_dir
        os.environ["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
        import nexttransformer.train as train_mod
        from nexttransformer.protocol.admission import data_layout
        from nexttransformer.protocol.spec import Protocol
        from nexttransformer.runtime.data import BestFitStream
        from nanochat.tokenizer import RustBPETokenizer

        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        tok = RustBPETokenizer.from_directory(Path(resources) / "tokenizer")
        p = Protocol()
        setup_code = extract_speedups_if(Path(tree_path) / "nexttransformer" / "train.py") if apply_speedups else None
        results = {}
        for world, test_ranks in [(8, [0]), (16, [0, 1]), (32, [0, 1, 3])]:
            for rank in test_ranks:
                s_rank, s_world, shares = data_layout(rank, world)
                share = rank % shares
                mb = 16
                acc = p.accumulation(mb, s_world) // shares
                stream_rows = shares * acc * mb
                stream = BestFitStream(Path(data_dir), tok, "train", s_rank, s_world, p.sequence_len)
                if apply_speedups and device.type == "cuda":
                    args = SimpleNamespace(speedups="exact", micro_batch=mb, eval_batch=mb,
                                           sparse_backend="reference", deterministic_attention=False, formal=True)
                    ns = dict(args=args, stream=stream, shares=shares, rank=rank, world=world,
                              stream_rank=s_rank, stream_world=s_world, stream_rows=stream_rows,
                              accumulation=acc, device=device, p=p)
                    exec(setup_code, train_mod.__dict__, ns)
                    stream = ns["stream"]
                steps_out = []
                for step in range(2):
                    batches = train_mod.share_batches(stream, mb, stream_rows, share, shares, device)
                    b_hashes = []
                    for _ in range(acc):
                        x, y = next(batches)
                        b_hashes.append((tensor_sha(x), tensor_sha(y)))
                    assert next(batches, None) is None, "share_batches did not exhaust"
                    sd = stream.state_dict()
                    buf = sd["buffer"]
                    buf_hash = (tensor_sha(buf["tokens"]), tensor_sha(buf["lengths"])) if isinstance(buf, dict) else hashlib.sha256(json.dumps(buf).encode()).hexdigest()
                    steps_out.append({
                        "batches": b_hashes,
                        "rows": int(sd["rows"]),
                        "cursor": sd["cursor"],
                        "buf": buf_hash,
                    })
                    if step == 0:
                        # Checkpoint reload round-trip check
                        fresh = BestFitStream(Path(data_dir), tok, "train", s_rank, s_world, p.sequence_len)
                        fresh.load_state_dict(sd)
                        fx, fy = fresh.batch(1, torch.device("cpu"))
                        steps_out[-1]["resume_probe"] = (tensor_sha(fx), tensor_sha(fy))
                results[f"w{world}_r{rank}"] = steps_out
        return results
    finally:
        if sys.path and sys.path[0] == tree_path:
            sys.path.pop(0)

ref_res = run_tree(ref_tree, apply_speedups=False)
cand_res = run_tree(cand_tree, apply_speedups=True)
mismatches = []
for k in sorted(ref_res):
    if ref_res[k] != cand_res.get(k):
        mismatches.append({"key": k, "ref": ref_res[k], "cand": cand_res.get(k)})
print(json.dumps({"ok": not mismatches, "checked": sorted(ref_res), "mismatches": mismatches}))
sys.exit(0 if not mismatches else 2)
'''
    env = base_env(out_dir, enable_fa3=False)
    r = subprocess.run([str(PY), '-c', script, str(ref_tree), str(cand_tree),
                        CFG['resources'], CFG['data_dir']],
                       capture_output=True, text=True, env=env, timeout=600)
    if r.returncode != 0:
        detail = r.stdout.strip()[-1000:] or r.stderr.strip()[-1000:]
        return False, detail
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
        return bool(info.get('ok')), info
    except Exception as exc:
        return False, f'parse error: {exc}; stdout={r.stdout[-500:]} stderr={r.stderr[-500:]}'


def coverage(tree, out_dir):
    """Gate 0: immutable protocol/model/optimizer/eval files, train/admission AST locks, and data equivalence."""
    ref = check_reference()
    diffs = []
    # 1. Immutable files + all nanochat/*.py
    immutable = list(recipe.IMMUTABLE_FILES) + [
        str(p.relative_to(ref)) for p in sorted((ref / 'nanochat').rglob('*.py'))
    ]
    for rel in immutable:
        rp, cp = ref / rel, Path(tree) / rel
        if not cp.exists():
            diffs.append(f'missing immutable file: {rel}')
        elif sha256_file(rp) != sha256_file(cp):
            diffs.append(f'modified immutable file: {rel}')
    # 2. Locked AST defs in train.py and admission.py
    train_names = list(recipe.IMMUTABLE_TRAIN_FUNCS) + ['__main__']
    ref_train = _ast_defs(ref / 'nexttransformer' / 'train.py', train_names)
    cand_train = _ast_defs(Path(tree) / 'nexttransformer' / 'train.py', train_names)
    for name in train_names:
        if ref_train.get(name) != cand_train.get(name):
            diffs.append(f'nexttransformer/train.py:{name} AST differs from reference')
    ref_adm = _ast_defs(ref / 'nexttransformer' / 'protocol' / 'admission.py', recipe.IMMUTABLE_ADMISSION_DEFS)
    cand_adm = _ast_defs(Path(tree) / 'nexttransformer' / 'protocol' / 'admission.py', recipe.IMMUTABLE_ADMISSION_DEFS)
    for name in recipe.IMMUTABLE_ADMISSION_DEFS:
        if ref_adm.get(name) != cand_adm.get(name):
            diffs.append(f'nexttransformer/protocol/admission.py:{name} AST differs from reference')
    if diffs:
        return 'ERROR', {'passed': False, 'stage': 'structure', 'diffs': diffs}

    ok, detail = _check_data_stream_equivalence(ref, tree, out_dir)
    if not ok:
        return 'INCORRECT', {'passed': False, 'stage': 'structure', 'verdict': 'data_mismatch', 'detail': detail}
    return None


# ---------------------------------------------------------------- Gate 1: timing & benefit

def time_tree(tree, out, tag, cand_env=None, profile=False, profile_iters=5):
    tcfg = CFG['timing']
    warmup = tcfg['warmup']
    total_steps = (warmup + profile_iters) if profile else (warmup + tcfg['window'] * tcfg['repeats'])
    run_out = Path(out) / f'run_{tag}'
    if NODE_RANK == 0:
        if run_out.exists():
            shutil.rmtree(run_out)
        run_out.mkdir(parents=True, exist_ok=True)
    _barrier(Path(out) / '.sync', f'pre_time_{tag}')

    port = _next_port()
    with scratch_dir(f'nextt-{tag}-') as tmp:
        env = base_env(tmp, cand_env=cand_env, pythonpath=[str(tree), str(ROOT)], enable_fa3=True)
        train_args = recipe.train_argv(
            tree, run_out, CFG['site_config'], CFG['resources'], CFG['data_dir'], total_steps,
        )
        if profile:
            argv = [str(BENCH / 'profile_runner.py'),
                    '--tree', str(tree),
                    '--profile-out', str(out),
                    '--profile-warmup', str(warmup),
                    '--profile-iters', str(profile_iters),
                    *train_args]
        else:
            argv = ['-m', 'nexttransformer.train', *train_args]
        cmd = launch_torchrun(argv, port)
        log_file = Path(out) / f'timing_{tag}_node{NODE_RANK}.log'
        g = run_gpu(cmd, cwd=str(tree), env=env, log_file=log_file, what=f'{tag} (n{NODE_RANK})',
                    timeout=TIMEOUT['profile' if profile else 'timing'])
    _barrier(Path(out) / '.sync', f'post_time_{tag}')
    if NODE_RANK != 0:
        return {'status': g['status'], 'returncode': g['returncode']}
    if g['status'] != 'ok' or g['returncode'] != 0:
        return {'status': 'ERROR', 'reason': g.get('reason') or f'{tag} exited {g["returncode"]}',
                'returncode': g['returncode'], 'wall_s': g['wall_s'], 'log': log_file.name}
    sigs = signatures(log_file)
    if sigs:
        return {'status': 'INVALID', 'reason': sigs[0]['reason'], 'signatures': sigs}
    if profile:
        parsed = recipe.parse_timing_metrics(run_out, warmup, profile_iters, 1)
        parsed['wall_s'] = g['wall_s']
        return parsed
    parsed = recipe.parse_timing_metrics(run_out, warmup, tcfg['window'], tcfg['repeats'])
    parsed['wall_s'] = g['wall_s']
    return parsed


def _check_fingerprints(ref_fp, cand_fp):
    diffs = {}
    for k in sorted(set(ref_fp) | set(cand_fp)):
        if ref_fp.get(k) != cand_fp.get(k):
            diffs[k] = {'ref': ref_fp.get(k), 'cand': cand_fp.get(k)}
    return diffs


def benefit(tree, out, cand_env=None, final=False):
    tcfg = CFG['timing']
    ref_src = check_reference()
    if final:
        with scratch_dir('nextt-ref-') as rtmp:
            ref_tree = materialize(ref_src, Path(rtmp) / 'reference')
            ref_a = time_tree(ref_tree, out, 'ref_a')
            cand = time_tree(tree, out, 'cand', cand_env=cand_env)
            ref_b = time_tree(ref_tree, out, 'ref_b')
        if NODE_RANK != 0:
            return 'ok', {}
        for label, r in (('ref_a', ref_a), ('cand', cand), ('ref_b', ref_b)):
            if r.get('status') != 'ok':
                return r.get('status', 'ERROR'), {'failed': label, 'reason': r.get('reason'), 'run': r}
        for label, r in (('cand', cand), ('ref_b', ref_b)):
            fp_diff = _check_fingerprints(ref_a['fingerprint'], r['fingerprint'])
            if fp_diff:
                return 'ERROR', {'reason': f'{label} fingerprint differs from ref_a', 'diffs': fp_diff}

        ref_mean = (ref_a['total_s'] + ref_b['total_s']) / 2.0
        ref_spread = abs(ref_a['total_s'] - ref_b['total_s']) / ref_mean
        speedup = round(ref_mean / cand['total_s'], 4)
        problems = []
        ref_file = ROOT / 'task' / 'timing_ref.json'
        if ref_file.exists():
            frozen = json.loads(ref_file.read_text())
            for label, r in (('ref_a', ref_a), ('ref_b', ref_b)):
                drift = abs(r['total_s'] - frozen['total_s']) / frozen['total_s']
                if drift > tcfg['frozen_band']:
                    problems.append(f'{label} drifted {drift:.1%} from frozen baseline (>{tcfg["frozen_band"]:.0%})')
            f_ratio = frozen['windows_s'][1] / frozen['windows_s'][0]
            for label, r, band in (('ref_a', ref_a, tcfg['window_band']),
                                   ('ref_b', ref_b, tcfg['window_band']),
                                   ('cand', cand, tcfg['window_band_candidate'])):
                ratio = r['windows_s'][1] / r['windows_s'][0]
                if abs(ratio - f_ratio) > band:
                    problems.append(f'{label} window ratio {ratio:.3f} vs frozen {f_ratio:.3f}')
        if ref_spread > tcfg['pair_band']:
            problems.append(f'ref_a vs ref_b spread {ref_spread:.1%} > {tcfg["pair_band"]:.0%}')
        perf = {
            'mode': 'final',
            'speedup': speedup,
            'reference_spread': round(ref_spread, 4),
            'reference_s_per_iteration': round((ref_a['s_per_iteration'] + ref_b['s_per_iteration']) / 2.0, 6),
            'candidate_s_per_iteration': cand['s_per_iteration'],
            'ref_a': ref_a, 'cand': cand, 'ref_b': ref_b,
            'problems': problems,
        }
        if problems:
            return 'INVALID', perf
        bar = max(CFG['benefit']['min_speedup'], 1.0 + 2.0 * ref_spread)
        perf['benefit'] = {
            'speedup': speedup, 'speedup_bar': round(bar, 4),
            'peak_memory_allocated_gib': cand['peak_memory_allocated_gib'],
            'reference_peak_memory_allocated_gib': round(
                (ref_a['peak_memory_allocated_gib'] + ref_b['peak_memory_allocated_gib']) / 2.0, 2),
            'passed': speedup > bar,
        }
        return ('ok' if perf['benefit']['passed'] else 'UNAVAILABLE'), perf

    # Non-final check: single candidate run vs frozen timing_ref.json
    cand = time_tree(tree, out, 'cand', cand_env=cand_env)
    if NODE_RANK != 0:
        return 'ok', {}
    if cand.get('status') != 'ok':
        return cand.get('status', 'ERROR'), {'failed': 'cand', 'reason': cand.get('reason'), 'run': cand}
    ref_file = ROOT / 'task' / 'timing_ref.json'
    if not ref_file.exists():
        return 'ERROR', {'reason': 'task/timing_ref.json missing; run baseline --freeze first'}
    frozen = json.loads(ref_file.read_text())
    fp_diff = _check_fingerprints(frozen['fingerprint'], cand['fingerprint'])
    if fp_diff:
        return 'ERROR', {'reason': 'candidate fingerprint differs from frozen reference', 'diffs': fp_diff}
    speedup = round(frozen['total_s'] / cand['total_s'], 4)
    spread = float(frozen.get('spread', 0.0))
    bar = max(CFG['benefit']['min_speedup'], 1.0 + 2.0 * spread)
    perf = {
        'mode': 'frozen_reference',
        'speedup': speedup,
        'reference_spread': round(spread, 4),
        'reference_s_per_iteration': frozen['s_per_iteration'],
        'candidate_s_per_iteration': cand['s_per_iteration'],
        'cand': cand,
        'benefit': {
            'speedup': speedup, 'speedup_bar': round(bar, 4),
            'peak_memory_allocated_gib': cand['peak_memory_allocated_gib'],
            'reference_peak_memory_allocated_gib': frozen['peak_memory_allocated_gib'],
            'passed': speedup > bar,
        },
    }
    return ('ok' if perf['benefit']['passed'] else 'UNAVAILABLE'), perf


# ---------------------------------------------------------------- Gate 2: bitwise numerics

def record_numerics(tree, rec_dir, log_file, cand_env=None):
    ncfg = CFG['numerics']
    rec_dir = Path(rec_dir)
    if rec_dir.exists():
        shutil.rmtree(rec_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    akw = json.dumps({
        'tree': str(tree),
        'resources': CFG['resources'],
        'data_dir': CFG['data_dir'],
        'config_rel': recipe.CONFIG_REL,
        'speedups': recipe.SPEEDUPS,
        'micro_batch': recipe.MICRO_BATCH,
    })
    with scratch_dir('nextt-num-') as tmp:
        env = base_env(tmp, cand_env=cand_env, pythonpath=[str(ROOT), str(tree)], enable_fa3=False)
        env['CUDA_VISIBLE_DEVICES'] = '0'
        env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        cmd = [str(PY), '-m', 'numerics', 'record',
               '--adapter', ncfg['adapter'],
               '--adapter-kwargs', akw,
               '--cases', str(ROOT / ncfg['cases']),
               '--out', str(rec_dir),
               '--deterministic',
               '--math-mode', CFG.get('math_mode', 'default'),
               '--sketch-dim', str(ncfg['sketch_dim'])]
        g = run_gpu(cmd, cwd=str(ROOT), env=env, log_file=log_file, what='numerics_record',
                    timeout=TIMEOUT['numerics'])
    return g


def numerics_gate(tree, out, cand_env=None):
    ncfg = CFG['numerics']
    ref_rec = ROOT / ncfg['ref']
    thresh = ROOT / ncfg['thresholds']
    if not ref_rec.is_dir() or not thresh.is_file():
        return {'status': 'ERROR', 'errors': ['frozen numerics ref or thresholds missing']}
    cand_rec = Path(out) / 'records' / 'cand'
    g = record_numerics(tree, cand_rec, Path(out) / 'numerics_record.log', cand_env=cand_env)
    if g['status'] != 'ok' or g['returncode'] != 0:
        return {'status': 'ERROR', 'errors': [g.get('reason') or f'numerics record exited {g["returncode"]}']}
    cmp_out = Path(out) / 'numerics_compare.json'
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    cmd = [str(PY), '-m', 'numerics', 'compare',
           '--ref', str(ref_rec), '--cand', str(cand_rec),
           '--thresholds', str(thresh), '--out', str(cmp_out)]
    for ex in ncfg.get('exclude', []):
        cmd += ['--exclude', ex]
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
    if not cmp_out.exists():
        return {'status': 'ERROR', 'errors': [f'numerics compare failed rc={r.returncode}: {r.stderr[-400:]}']}
    report = json.loads(cmp_out.read_text())
    if not ncfg.get('keep_records', False):
        shutil.rmtree(cand_rec, ignore_errors=True)
    return report


def _is_bitwise_n0(rep):
    return (rep.get('status') == 'PASS'
            and rep.get('measured_tier') == 'N0'
            and rep.get('bitwise_trusted') is True
            and rep.get('checked', 0) > 0
            and rep.get('bitwise_identical') == rep.get('checked'))


# ---------------------------------------------------------------- verdict & CLI

def evaluate(tree, out, skip_timing=False, cand_env=None, quick=False, final=False):
    cand_env = cand_env or {}
    sync_dir = Path(out) / '.sync'

    # Gate 0 runs on node 0, then broadcasts proceed/stop to worker nodes.
    if NODE_RANK == 0:
        failed = coverage(tree, out)
        g0 = {'ok': failed is None, 'failed': failed}
    else:
        g0 = None
    g0 = _broadcast_decision(sync_dir, 'gate0', g0)
    if not g0['ok']:
        return g0['failed'][0], g0['failed'][1], None

    if quick:
        if NODE_RANK != 0:
            _barrier(sync_dir, 'after_quick')
            return 'PASS', {}, None
        num = numerics_gate(tree, out, cand_env)
        _barrier(sync_dir, 'after_quick')
        if num.get('exact_failures'):
            return 'INCORRECT', {'passed': False, 'stage': 'structure', 'verdict': 'structure', 'numerics': num}, None
        if num.get('errors') or num.get('status') not in ('PASS', 'INCORRECT'):
            return 'ERROR', {'passed': False, 'stage': 'structure', 'numerics': num}, None
        tier = num.get('measured_tier')
        ok_n0 = _is_bitwise_n0(num)
        return ('PASS' if ok_n0 else 'INCORRECT'), {
            'passed': ok_n0, 'stage': 'bitwise (quick: gate 1 not run)',
            'verdict': 'bitwise' if ok_n0 else 'not_bitwise',
            'bitwise': ok_n0, 'measured_tier': tier, 'numerics': num,
        }, None

    performance = None
    if not skip_timing:
        status, performance = benefit(tree, out, cand_env, final=final)
        g1 = _broadcast_decision(sync_dir, 'gate1', {'status': status} if NODE_RANK == 0 else None)
        if NODE_RANK != 0:
            if g1['status'] != 'ok':
                return g1['status'], {}, None
        else:
            if status in ('ERROR', 'INVALID'):
                return status, {'passed': False, 'stage': 'benefit',
                                'note': (performance or {}).get('reason')
                                or '; '.join((performance or {}).get('problems') or []) or 'timing failed'}, performance
            if status == 'UNAVAILABLE':
                performance['measured_speedup'] = performance.pop('speedup')
                return 'UNAVAILABLE', {'passed': None, 'stage': 'benefit', 'verdict': 'no_benefit',
                                       'note': 'not faster than reference: rejected without precision check'}, performance

    if NODE_RANK != 0:
        _barrier(sync_dir, 'after_gate2')
        return 'PASS', {}, None

    num = numerics_gate(tree, out, cand_env)
    _barrier(sync_dir, 'after_gate2')
    tier = num.get('measured_tier')
    ok_n0 = _is_bitwise_n0(num)
    correctness = {'stage': 'bitwise', 'measured_tier': tier, 'bitwise': ok_n0, 'numerics': num}
    if num.get('exact_failures'):
        return 'INCORRECT', dict(correctness, passed=False, verdict='structure',
                                 note='exact checks failed: candidate does different work'), performance
    if num.get('errors') or num.get('status') not in ('PASS', 'INCORRECT'):
        return 'ERROR', dict(correctness, passed=False, note='numerics could not compare records'), performance
    if tier not in TIERS or TIERS.index(tier) > TIERS.index(CFG['agent_max_tier']):
        return 'INCORRECT', dict(correctness, passed=False, verdict='needs_signoff',
                                 note=f'measured tier {tier} exceeds {CFG["agent_max_tier"]}'), performance
    if ok_n0:
        return 'PASS', dict(correctness, passed=True, verdict='bitwise'), performance
    return 'INCORRECT', dict(correctness, passed=False, verdict='not_bitwise',
                             note='candidate is not bitwise identical (Tier N0 required)'), performance


def guarded(out, fn, tree_src=None):
    out.mkdir(parents=True, exist_ok=True)
    if NODE_RANK == 0:
        start = verify_inputs('start')
    else:
        start = None
    start = _broadcast_decision(out / '.sync', 'inputs_start', start)
    if not start['ok']:
        return {'status': 'ERROR', 'stage': 'inputs', 'inputs': [start],
                'note': 'a frozen input differs from task/formulation.json; nothing was measured'}
    if tree_src is None:
        res = fn(None)
    else:
        with scratch_dir('nextt-src-') as tmp:
            tree = materialize(tree_src, Path(tmp) / 'tree')
            digest = tree_digest(tree) if NODE_RANK == 0 else None
            try:
                res = fn(tree)
            except SystemExit as exc:
                res = {'status': 'ERROR', 'note': f'the evaluation stopped: {exc}'}
            if NODE_RANK == 0:
                res['source_digest'] = digest
                if tree_digest(tree) != digest:
                    res['status'] = 'ERROR'
                    res['note'] = 'the tree changed while being measured'
    if NODE_RANK == 0:
        end = verify_inputs('end')
        res['inputs'] = [start, end]
        if not end['ok']:
            res['status'] = 'ERROR'
            res['note'] = 'a frozen input changed during the run'
    return res


def finish(out, name, res):
    if NODE_RANK != 0:
        return 0
    res['cost'] = cost()
    res['evaluator_sha256'] = evaluator_sha256()
    res['finished'] = datetime.now().isoformat(timespec='seconds')
    (out / name).write_text(json.dumps(res, indent=1, default=str) + '\n')
    log(f'wrote {out / name}: status {res.get("status")}')
    summary = {'status': res.get('status')}
    perf = res.get('performance')
    if isinstance(perf, dict):
        summary['speedup'] = perf.get('speedup', perf.get('measured_speedup'))
    for k in ('speedup_vs_frozen_reference', 's_per_iteration'):
        if k in res:
            summary[k] = res[k]
    print(json.dumps(summary), flush=True)
    return 0 if res.get('status') in ('PASS', 'ok') else 1


def cmd_check(a):
    out = Path(a.out).resolve()
    if a.final and not (ROOT / 'task' / 'final-evaluation').exists():
        raise SystemExit('--final requires task/final-evaluation (written by the harness outside the sandbox)')
    cand_env = candidate_environment(a.config)

    def run(tree):
        status, correctness, performance = evaluate(
            tree, out, skip_timing=a.skip_timing, cand_env=cand_env, quick=a.quick, final=a.final,
        )
        return {
            'status': status,
            'final': bool(a.final),
            'quick': bool(a.quick),
            'n1': False,
            'skip_timing': bool(a.skip_timing),
            'tree': str(Path(a.tree).resolve()),
            'config': a.config,
            'environment': cand_env,
            'correctness': correctness,
            'performance': performance,
        }
    return finish(out, 'check.json', guarded(out, run, Path(a.tree).resolve()))


def cmd_time(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        res = time_tree(tree, out, 'tree', cand_env=cand_env)
        if NODE_RANK != 0:
            return res
        ref_file = ROOT / 'task' / 'timing_ref.json'
        if ref_file.exists():
            frozen = json.loads(ref_file.read_text())
            if res.get('status') == 'ok':
                res['speedup_vs_frozen_reference'] = round(frozen['total_s'] / res['total_s'], 4)
            res['frozen_reference_s_per_iteration'] = frozen['s_per_iteration']
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
    return finish(out, 'time.json', guarded(out, run, Path(a.tree).resolve()))


CATEGORIES = [
    ('nccl', r'nccl'),
    ('attention', r'fmha|flash|attention|mem_eff|cutlass.*attention|sdpa'),
    ('gemm', r'gemm|cutlass|sm90_xmma|sm80_xmma|cublas|hopper_|s16816|nvjet'),
    ('norm', r'norm'),
    ('optimizer', r'adam|muon|multi_tensor|foreach|polar'),
    ('memcpy/cast', r'copy|memcpy|cast|convert|_to_copy|memset'),
    ('triton', r'^triton_|_kernel'),
    ('elementwise/reduce', r'elementwise|reduce|vectorized|unrolled|index|cat|relu|softmax|mul|add'),
]


def categorize(kernels):
    cats = {}
    for k in kernels:
        n = k['name'].lower()
        cat = next((c for c, rx in CATEGORIES if re.search(rx, n)), 'other')
        cats[cat] = cats.get(cat, 0.0) + k['total_ms']
    return {k: round(v, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}


def cmd_profile(a):
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        res = time_tree(tree, out, 'profile', cand_env=cand_env, profile=True, profile_iters=a.iters)
        if NODE_RANK != 0 or res.get('status') != 'ok':
            return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
        tp_path = out / 'timing_profile.torchprof.json'
        trace_path = out / 'timing_profile.trace.json'
        md = [
            '# profile', '',
            f'tree {a.tree}, config {a.config}', '',
            f'world_size={res["fingerprint"]["world_size"]}, device={res["fingerprint"]["device"]}, '
            f'mb={res["fingerprint"]["micro_batch"]}, acc={res["fingerprint"]["accumulation"]}, '
            f'attention={res["fingerprint"]["native_attention"]}, speedups={res["fingerprint"]["speedups"]}', '',
            f'Measured {a.iters} steps after {CFG["timing"]["warmup"]} warmup steps (instrumented; not comparable to `time`):',
            f'- mean step_seconds: {res["s_per_iteration"]:.4f} s',
            f'- mean data_seconds: {res["mean_data_s"]:.4f} s ({res["mean_data_s"]/max(res["s_per_iteration"],1e-6)*100:.1f}%)',
            f'- mean optimizer_seconds: {res["mean_optimizer_s"]:.4f} s ({res["mean_optimizer_s"]/max(res["s_per_iteration"],1e-6)*100:.1f}%)',
            f'- mean compute+comm_seconds: {res["s_per_iteration"] - res["mean_data_s"] - res["mean_optimizer_s"]:.4f} s',
            f'- mean mfu_theory: {res["mean_mfu_theory"]*100:.2f}%, peak_memory_gib: {res["peak_memory_allocated_gib"]:.2f} GiB',
            f'- per-step host seconds (all steps): {res["step_seconds"]}',
            f'- per-step data seconds (all steps): {res["data_seconds"]}',
        ]
        if tp_path.exists():
            summ = json.loads(tp_path.read_text())
            summ['categories_ms'] = categorize(summ['kernels'])
            res['torch_profile'] = summ
            res['trace'] = str(trace_path)
            md += ['', '## kernel time by category (ms, rank 0)', '', '| category | ms |', '|---|---|']
            md += [f'| {k} | {v} |' for k, v in summ['categories_ms'].items()]
            md += ['', '## top kernels (rank 0)', '', '| ms | calls | share | kernel |', '|---|---|---|---|']
            md += [f'| {k["total_ms"]} | {k["calls"]} | {k["share_of_kernel_time"]} | `{k["name"][:140]}` |'
                   for k in summ['kernels'][:35]]
            md += ['', '## top CPU ops (self time, rank 0)', '', '| ms | calls | op |', '|---|---|---|']
            md += [f'| {o["self_cpu_ms"]} | {o["calls"]} | `{o["name"][:120]}` |' for o in summ['cpu_ops_self_time'][:25]]
        if trace_path.exists() and (BENCH / 'kernel_util.py').exists():
            ku_out = out / 'kernel_util.md'
            r = subprocess.run([str(PY), str(BENCH / 'kernel_util.py'), str(trace_path)],
                               capture_output=True, text=True, timeout=300)
            if r.returncode == 0 and r.stdout.strip():
                ku_out.write_text(r.stdout)
                res['kernel_util'] = str(ku_out)
                md += ['', '## kernel utilization report', '', r.stdout]
        (out / 'profile.md').write_text('\n'.join(md) + '\n')
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
    return finish(out, 'profile.json', guarded(out, run, Path(a.tree).resolve()))


def cmd_baseline(a):
    out = Path(a.out).resolve()

    def run(_):
        ref_src = check_reference()
        with scratch_dir('nextt-ref-') as tmp:
            tree = materialize(ref_src, Path(tmp) / 'reference')
            runs = {k: time_tree(tree, out, k) for k in ('ref_a', 'ref_b', 'ref_c')}
        if NODE_RANK != 0:
            return {'status': 'ok'}
        ok = [v for v in runs.values() if v.get('status') == 'ok']
        if len(ok) != len(runs):
            return {'status': 'ERROR', 'runs': runs}
        tots = [v['total_s'] for v in ok]
        mean_tot = round(statistics.mean(tots), 6)
        spread = round((max(tots) - min(tots)) / mean_tot, 6)
        mean_w = [round(statistics.mean(v['windows_s'][i] for v in ok), 6)
                  for i in range(CFG['timing']['repeats'])]
        summary = {
            'status': 'ok',
            'total_s': mean_tot,
            's_per_iteration': round(statistics.mean(v['s_per_iteration'] for v in ok), 6),
            'mean_data_s': round(statistics.mean(v['mean_data_s'] for v in ok), 6),
            'mean_optimizer_s': round(statistics.mean(v['mean_optimizer_s'] for v in ok), 6),
            'mean_tokens_per_second': round(statistics.mean(v['mean_tokens_per_second'] for v in ok), 1),
            'mean_mfu_theory': round(statistics.mean(v['mean_mfu_theory'] for v in ok), 6),
            'peak_memory_allocated_gib': round(max(v['peak_memory_allocated_gib'] for v in ok), 2),
            'windows_s': mean_w,
            'spread': spread,
            'fingerprint': ok[0]['fingerprint'],
            'runs': runs,
        }
        if a.freeze:
            (ROOT / 'task').mkdir(parents=True, exist_ok=True)
            (ROOT / 'task' / 'timing_ref.json').write_text(json.dumps(summary, indent=1) + '\n')
            log('froze task/timing_ref.json')
        return summary
    return finish(out, 'baseline.json', guarded(out, run))


def cmd_freeze_numerics(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if NODE_RANK != 0:
        return 0
    ref_src = check_reference()
    ref_dir = ROOT / CFG['numerics']['ref']
    rep_dir = out / 'ref_repeat'
    thresh_path = ROOT / CFG['numerics']['thresholds']
    with scratch_dir('nextt-numref-') as tmp:
        tree = materialize(ref_src, Path(tmp) / 'reference')
        g1 = record_numerics(tree, ref_dir, out / 'ref_record_1.log')
        if g1['status'] != 'ok' or g1['returncode'] != 0:
            raise SystemExit(f'ref record 1 failed: {g1}')
        g2 = record_numerics(tree, rep_dir, out / 'ref_record_2.log')
        if g2['status'] != 'ok' or g2['returncode'] != 0:
            raise SystemExit(f'ref record 2 failed: {g2}')
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r_cal = subprocess.run([
        str(PY), '-m', 'numerics', 'calibrate',
        '--ref', str(ref_dir), '--variants', str(rep_dir), '--out', str(thresh_path),
    ], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    cmp_out = out / 'self_repeat_compare.json'
    r_cmp = subprocess.run([
        str(PY), '-m', 'numerics', 'compare',
        '--ref', str(ref_dir), '--cand', str(rep_dir),
        '--thresholds', str(thresh_path), '--out', str(cmp_out),
    ], cwd=str(ROOT), env=env, capture_output=True, text=True)
    rep = json.loads(cmp_out.read_text())
    if not _is_bitwise_n0(rep):
        raise SystemExit(f'reference is NOT bitwise self-repeatable! {json.dumps(rep, indent=2)[:1500]}')
    log(f'reference bitwise self-repeatability VERIFIED (Tier N0); calibrate: {r_cal.stdout.strip()}')
    # Run numerics selftest on the frozen records
    st_out = out / 'selftest.json'
    r_st = subprocess.run([
        str(PY), '-m', 'numerics', 'selftest',
        '--ref', str(ref_dir), '--variant', str(rep_dir),
        '--thresholds', str(thresh_path), '--out', str(st_out),
    ], cwd=str(ROOT), env=env, capture_output=True, text=True)
    if r_st.returncode != 0:
        raise SystemExit(f'numerics selftest failed: {r_st.stdout} {r_st.stderr}')
    log(f'numerics selftest PASSED: {r_st.stdout.strip()}')
    shutil.rmtree(rep_dir, ignore_errors=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('check')
    c.add_argument('--tree', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--config')
    c.add_argument('--quick', action='store_true')
    c.add_argument('--skip-timing', action='store_true')
    c.add_argument('--final', action='store_true', help=argparse.SUPPRESS)

    t = sub.add_parser('time')
    t.add_argument('--tree', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--config')

    pr = sub.add_parser('profile')
    pr.add_argument('--tree', required=True)
    pr.add_argument('--out', required=True)
    pr.add_argument('--config')
    pr.add_argument('--iters', type=int, default=5)

    b = sub.add_parser('baseline')
    b.add_argument('--out', required=True)
    b.add_argument('--freeze', action='store_true')

    fn = sub.add_parser('freeze-numerics')
    fn.add_argument('--out', required=True)

    a = p.parse_args()
    rc = {
        'check': cmd_check,
        'time': cmd_time,
        'profile': cmd_profile,
        'baseline': cmd_baseline,
        'freeze-numerics': cmd_freeze_numerics,
    }[a.cmd](a)
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
