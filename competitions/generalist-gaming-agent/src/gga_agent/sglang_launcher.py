"""Offline SGLang server launchers for Kaggle RTX Pro 6000 (Blackwell SM120).

Supports:
  - flashnext: Qwen3.8-Flash-Next (125B MoE, 6B active, W4A16 AutoRound + albucino MTP drafter)
               via Pennyroyal v2.5.3 + optional prebuilt SM120 cache (ozertuu/gga-sglang-cache-builder).
  - qwen4:     Qwen4-35B-A3B-FP8 (35B MoE, 3B active, FP8 + in-checkpoint MTP) via sglang-qwen4-cu130.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

TOKEN_MAP_SHA = "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
TOKENIZER_SHA = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
EXPERT_TARGET = r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
DENSE_IGNORE = r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"


def run_cmd(cmd: list[Any], *, check: bool = True, env: dict[str, str] | None = None):
    scmd = [str(c) for c in cmd]
    print("$", shlex.join(scmd), flush=True)
    res = subprocess.run(scmd, text=True, capture_output=True, env=env)
    if res.stdout.strip():
        print(res.stdout.strip()[-6000:], flush=True)
    if res.stderr.strip() and res.returncode:
        print(res.stderr.strip()[-6000:], flush=True)
    if check and res.returncode:
        raise RuntimeError(f"Command failed ({res.returncode}): {shlex.join(scmd)}")
    return res


def find_unique(root: str | Path, name: str, *, directory: bool = False, required: bool = True) -> Path | None:
    root = Path(root)
    direct = root if root.name == name else root / name
    valid = (lambda p: p.is_dir()) if directory else (lambda p: p.is_file())
    if valid(direct):
        return direct
    hits = sorted(p for p in root.rglob(name) if valid(p))
    if len(hits) > 1:
        raise RuntimeError(f"Multiple {name} matches under {root}: {hits}")
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"{name} not found under {root}")
    return None


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def indexed_shards(root: str | Path) -> tuple[dict[str, Any], list[str]]:
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    if not names:
        raise RuntimeError(f"Empty weight index: {root}")
    for name in names:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError(f"Invalid shard path: {name}")
        p = root / rel
        if not p.is_file() or p.stat().st_size < 8:
            raise RuntimeError(f"Missing/empty shard: {p}")
    return index, names


def precache(*paths: str, threads: int = 8) -> None:
    t0 = time.time()
    chunk_size = 32 * 1024 * 1024
    chunks: list[tuple[int, str, int, int]] = []
    total_size = 0
    file_count = 0

    def _add(idx: int, path: str) -> None:
        nonlocal total_size, file_count
        sz = os.path.getsize(path)
        total_size += sz
        file_count += 1
        for offset in range(0, max(sz, 1), chunk_size):
            chunks.append((idx, path, offset, min(chunk_size, sz - offset)))

    for idx, p in enumerate(paths):
        if not p:
            continue
        with contextlib.suppress(Exception):
            if os.path.isfile(p):
                _add(idx, p)
            else:
                for root, _, files in os.walk(p):
                    for fn in files:
                        fp = os.path.join(root, fn)
                        if os.path.isfile(fp):
                            _add(idx, fp)

    chunks.sort()
    local = threading.local()

    def _read(chunk: tuple[int, str, int, int]) -> None:
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = local.buf = bytearray(chunk_size)
        _, path, offset, _ = chunk
        with contextlib.suppress(Exception):
            with open(path, "rb") as f:
                f.seek(offset)
                rem = chunk_size
                for _ in range(1024):
                    n = f.readinto(buf)
                    if not n:
                        break
                    rem -= n
                    if rem <= 0:
                        break

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(_read, chunks))
    print(f"Precached {file_count} files ({total_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)


def _py_version(exe: str | None) -> tuple[int, int, bool] | None:
    if not exe or not os.path.isfile(exe):
        return None
    try:
        out = subprocess.run(
            [
                exe, "-c",
                "import sys, sysconfig, os; print(sys.version_info[0], sys.version_info[1], "
                "int(os.path.isfile(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))))",
            ],
            text=True, capture_output=True, timeout=30,
        ).stdout.split()
        return int(out[0]), int(out[1]), bool(int(out[2]))
    except Exception:
        return None


def _usable312(exe: str | None) -> bool:
    v = _py_version(exe)
    return v is not None and v[:2] == (3, 12) and v[2]


def find_python312() -> str:
    """Locate CPython 3.12 with headers on the host or unpack py312-portable (.tar.gz / .tgz.bin)."""
    cands = [
        shutil.which("python3.12"), "/usr/bin/python3.12", "/usr/local/bin/python3.12",
        "/opt/conda/bin/python3.12",
        *sorted(glob.glob("/opt/conda/envs/*/bin/python3.12")),
        *sorted(glob.glob("/root/.local/share/uv/python/cpython-3.12*/bin/python3.12")),
        "/tmp/py312/python/bin/python3.12",
    ]
    for exe in cands:
        if _usable312(exe):
            return str(exe)

    dest = Path("/tmp/py312")
    root = Path("/kaggle/input")
    tars = sorted(
        p for pat in ("cpython-3.12*x86_64*linux-gnu*.tar.gz", "cpython-3.12*x86_64*linux-gnu*.tgz*")
        for p in root.rglob(pat)
        if p.is_file()
    )
    dirs = sorted(
        p.parents[1] for p in root.rglob("python3.12")
        if p.parent.name == "bin" and (p.parents[1] / "include").is_dir()
    )
    if tars:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        print(f"Extracting portable Python 3.12 from {tars[0]} ...", flush=True)
        with tarfile.open(tars[0], "r:gz") as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(dest, filter="tar")
            else:
                tf.extractall(dest)
    elif dirs:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(dirs[0], dest / "python", symlinks=True)
    else:
        raise RuntimeError(
            "No Python 3.12 with headers found. Attach carsonrodrigues/py312-portable or pin a Python 3.12 image."
        )

    exe = dest / "python/bin/python3.12"
    for p in (dest / "python/bin").iterdir():
        with contextlib.suppress(Exception):
            p.chmod(0o755)
    if not _usable312(str(exe)):
        raise RuntimeError(f"Unpacked Python 3.12 at {exe} does not run or lacks headers")
    return str(exe)


def prepare_draft_view(target: str | Path, source_root: str | Path, work_root: str | Path) -> Path:
    target, source_root, work_root = map(Path, (target, source_root, work_root))
    configs = [source_root / "config.json"] if (source_root / "config.json").is_file() else []
    configs += sorted(p for p in source_root.rglob("config.json") if p not in configs)
    candidates = []
    for path in configs:
        cfg = json.loads(path.read_text())
        q = cfg.get("quantization_config", {})
        if q.get("quant_method") == "compressed-tensors" and "mtp_routed_experts" in q.get("config_groups", {}):
            candidates.append((path.parent, cfg))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected 1 INT4 g32 MTP checkpoint under {source_root}; found {len(candidates)}")
    source, cfg = candidates[0]
    index, shards = indexed_shards(source)
    if not any(k.startswith("mtp.layers.0.mlp.experts.") for k in index["weight_map"]):
        raise RuntimeError("Draft index missing mtp.layers.0.mlp.experts")
    cfg = copy.deepcopy(cfg)
    q = cfg["quantization_config"]
    group = q["config_groups"]["mtp_routed_experts"]
    group["targets"] = [EXPERT_TARGET]
    q["ignore"] = [DENSE_IGNORE]
    identity = json.dumps({"source": str(source.resolve()), "target": str(target.resolve()), "config": cfg}, sort_keys=True)
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    view = work_root / f"draft-view-{suffix}"
    view.mkdir(parents=True, exist_ok=True)
    cfg_path = view / "config.json"
    cfg_text = json.dumps(cfg, indent=2) + "\n"
    if not cfg_path.exists():
        cfg_path.write_text(cfg_text)
    links = {name: source / name for name in shards}
    links["model.safetensors.index.json"] = source / "model.safetensors.index.json"
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json"):
        if (target / name).is_file():
            links[name] = target / name
    for name, src in links.items():
        dest = view / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() and not dest.is_symlink():
            dest.symlink_to(src.resolve())
    print(f"Draft view ready: {view} ({len(shards)} shards)", flush=True)
    return view


def prepare_flashnext(
    model_dir: str | Path,
    draft_dir: str | Path | None,
    wheelhouse_dir: str | Path,
    port: int = 8001,
    served_name: str = "flashnext",
    prefix: str = "/tmp/sgl-intel",
    ctx_len: int = 64 * 1024,
) -> tuple[list[str], dict[str, str]]:
    model_dir = str(Path(model_dir).expanduser().resolve())
    assert Path(model_dir).is_dir(), f"model dir not found: {model_dir}"
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", int(port))) == 0:
            raise RuntimeError(f"Port {port} is already occupied")

    venv = f"{prefix}/venv"
    python_exe = f"{venv}/bin/python"
    sglang_bin = f"{venv}/bin/sglang"
    Path(prefix).mkdir(parents=True, exist_ok=True)

    wheels = find_unique(wheelhouse_dir, "wheels", directory=True)
    lock = find_unique(wheelhouse_dir, "requirements.lock")
    assert wheels is not None and lock is not None
    sglang_wheels = sorted(wheels.glob("sglang-*.whl"))
    assert len(sglang_wheels) == 1, f"Expected 1 sglang wheel, found {sglang_wheels}"
    wheel = sglang_wheels[0]
    marker = Path(prefix) / "installed-bundle.txt"

    install_env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1")
    install_env.pop("PYTHONPATH", None)

    prebuilt = next((p for p in Path("/kaggle/input").rglob("sgl-intel-prebuilt.tar*") if p.is_file()), None)
    if prebuilt is not None and not Path(sglang_bin).exists():
        t_ext = time.time()
        print(f"Extracting prebuilt SGLang + SM120 cache from {prebuilt} ...", flush=True)
        if prebuilt.name.endswith(".zst"):
            subprocess.run(f"tar -I zstd -xf {shlex.quote(str(prebuilt))} -C {shlex.quote(prefix)}", shell=True, check=True)
        else:
            subprocess.run(f"tar -xf {shlex.quote(str(prebuilt))} -C {shlex.quote(prefix)}", shell=True, check=True)
        for lc in Path(venv).rglob("libcuda.so"):
            lc.unlink(missing_ok=True)
        marker.write_text("install")
        print(f"Extracted prebuilt cache in {time.time() - t_ext:.1f}s", flush=True)

    if not Path(sglang_bin).exists() or not marker.is_file() or (_py_version(python_exe) or (0, 0))[:2] != (3, 12):
        py312 = find_python312()
        print(f"Installing Pennyroyal offline into {venv} with {py312} ...", flush=True)
        uv_wheels = sorted(wheels.glob("uv-*.whl"))
        assert len(uv_wheels) == 1, "Expected 1 uv wheel"
        uv_bin = Path(prefix) / "bin/uv"
        uv_bin.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(uv_wheels[0]) as zf:
            members = [n for n in zf.namelist() if Path(n).name == "uv" and not n.endswith("/")]
            assert len(members) == 1
            uv_bin.write_bytes(zf.read(members[0]))
        uv_bin.chmod(0o755)
        if Path(python_exe).exists() and (_py_version(python_exe) or (0, 0))[:2] != (3, 12):
            shutil.rmtree(venv, ignore_errors=True)
        if not Path(python_exe).exists():
            run_cmd([uv_bin, "venv", "--python", py312, venv], env=install_env)
        inst = [uv_bin, "pip", "install", "--python", python_exe, "--no-index", "--find-links", str(wheels)]
        run_cmd(inst + ["-r", str(lock)], env=install_env)
        run_cmd(inst + ["--reinstall", "--no-deps", str(wheel)], env=install_env)
        marker.write_text("install")
    else:
        print(f"Prebuilt SGLang venv ready at {venv}", flush=True)

    cu13 = sorted(Path(venv).glob("lib/python*/site-packages/nvidia/cu13"))
    if not cu13 or not (cu13[0] / "bin/nvcc").is_file():
        raise RuntimeError("Bundled CUDA 13 nvcc missing")
    cuda_home = str(cu13[0])
    libdir = Path(cuda_home) / "lib"
    lib64 = Path(cuda_home) / "lib64"
    if not lib64.exists() and not lib64.is_symlink():
        lib64.symlink_to("lib")
    for so in sorted(libdir.glob("*.so.*")):
        link = libdir / re.sub(r"\.so\..*$", ".so", so.name)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(so.name)
    if not (libdir / "libcuda.so").exists():
        cands = []
        for d in ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
            cands += sorted(p for p in Path(d).glob("libcuda.so*") if p.is_file())
        if not cands:
            maps = run_cmd([python_exe, "-c", 'import torch; torch.cuda.init(); print(open("/proc/self/maps").read())'], env=install_env).stdout
            cands = [Path(p) for p in re.findall(r"(/[^\s]*libcuda\.so[^\s]*)", maps)]
        if not cands:
            raise RuntimeError("GPU driver libcuda.so not found")
        link = libdir / "libcuda.so"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(cands[0].resolve())

    cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), None)
    assert cxx and shutil.which(cxx.replace("g++", "gcc")), "Host C++ compiler missing"
    cc = cxx.replace("g++", "gcc")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cache = f"{prefix}/cache"
    for name in ("huggingface", "torch", "torchinductor", "triton", "flashinfer", "cuda", "sglang/jit"):
        Path(cache, name).mkdir(parents=True, exist_ok=True)
    env.update({
        "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_HOME": cuda_home, "CUDACXX": f"{cuda_home}/bin/nvcc",
        "PATH": f"{cuda_home}/bin:{venv}/bin:" + env.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{cuda_home}/lib64:{cuda_home}/lib:" + env.get("LD_LIBRARY_PATH", ""),
        "CC": cc, "CXX": cxx, "CUDAHOSTCXX": cxx, "TORCH_CUDA_ARCH_LIST": "12.0",
        "HF_HOME": f"{cache}/huggingface", "XDG_CACHE_HOME": cache,
        "TORCH_HOME": f"{cache}/torch", "CUDA_CACHE_PATH": f"{cache}/cuda",
        "TORCHINDUCTOR_CACHE_DIR": f"{cache}/torchinductor", "TRITON_CACHE_DIR": f"{cache}/triton",
        "FLASHINFER_WORKSPACE_BASE": f"{cache}/flashinfer",
        "SGLANG_CACHE_DIR": f"{cache}/sglang", "SGLANG_JIT_CACHE_DIR": f"{cache}/sglang/jit",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "TOKENIZERS_PARALLELISM": "false",
        "MAX_JOBS": "8", "CMAKE_BUILD_PARALLEL_LEVEL": "8",
        "FLASHINFER_NINJA_JOBS": "8", "FLASHINFER_NVCC_THREADS": "2", "TORCHINDUCTOR_COMPILE_THREADS": "8",
        "SGLANG_ENABLE_SM120_LOWM_BF16_GEMM": "1", "SGLANG_SM120_ONLINE_MXFP8": "0",
        "SGLANG_SM120_LOWM_FP8_WEIGHT": "0", "SGLANG_SM120_LM_HEAD_FP8": "0",
        "SGLANG_MAMBA_CONV_DTYPE": "bfloat16", "SGLANG_NUMA_BIND_V2": "false",
        "SGLANG_MM_PREPROCESS_DEVICE": "cpu", "NUMPY_MADVISE_HUGEPAGE": "0",
    })

    run_cmd([python_exe, "-c", "import sglang, torch; print('sglang', sglang.__version__, '| torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"], env=env)

    spec = bool(draft_dir and Path(draft_dir).is_dir())
    draft_view = prepare_draft_view(model_dir, draft_dir, prefix) if spec else None

    args = [
        sglang_bin, "serve", "--model-path", model_dir, "--load-format", "safetensors",
        "--model-loader-extra-config", '{"enable_multithread_load":false}',
        "--served-model-name", served_name, "--host", "127.0.0.1", "--port", str(port),
        "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--quantization", "auto-round",
        "--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.94",
        "--context-length", str(ctx_len), "--page-size", "64",
        "--max-running-requests", "2", "--chunked-prefill-size", "8192", "--max-prefill-tokens", "16384",
        "--cuda-graph-max-bs-decode", "2", "--cuda-graph-bs-decode", "1", "2",
        "--mamba-ssm-dtype", "bfloat16", "--max-mamba-cache-size", "16",
        "--mamba-radix-cache-strategy", "extra_buffer", "--mamba-track-interval", "64",
        "--mamba-backend", "flashinfer", "--linear-attn-decode-backend", "flashinfer",
        "--linear-attn-prefill-backend", "flashinfer",
        "--moe-runner-backend", "auto", "--ple-offload-embedding", "--trust-remote-code",
        "--mm-feature-transport", "cpu", "--image-processor-backend", "pil",
        "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
        "--default-chat-template-kwargs", '{"preserve_thinking":true}',
        "--watchdog-timeout", "1800", "--schedule-policy", "lpm", "--warmups", "structured_output",
        "--enable-cache-report", "--enable-metrics", "--enable-request-time-stats-logging",
        "--weight-loader-prefetch-checkpoints", "--weight-loader-drop-cache-after-load",
        "--gdn-mtp-cache-mode", "none",
    ]
    tmpl = Path(model_dir, "chat_template.jinja")
    if tmpl.is_file():
        args += ["--chat-template", str(tmpl)]
    if spec and draft_view is not None:
        args += [
            "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
            "--speculative-draft-model-path", str(draft_view),
            "--speculative-draft-model-quantization", "compressed-tensors",
            "--speculative-moe-runner-backend", "auto",
            "--speculative-draft-kv-cache-dtype", "fp8_e4m3",
            "--speculative-accept-threshold-single", "1.0",
            "--speculative-accept-threshold-acc", "1.0",
        ]
        tok = find_unique(wheelhouse_dir, "hot_tokens_64k.pt", required=False) or find_unique(wheelhouse_dir, "flash-next-64k.pt", required=False)
        if tok is not None and sha256_file(tok) == TOKEN_MAP_SHA and sha256_file(Path(model_dir, "tokenizer.json")) == TOKENIZER_SHA:
            args += ["--speculative-token-map", str(tok)]
    return args, env


def prepare_qwen4(
    model_dir: str | Path,
    sglang_bundle_dir: str | Path,
    cuda_bundle_dir: str | Path,
    port: int = 8001,
    served_name: str = "qwen4",
    cache_dir: str = "/tmp/sgl-cache",
    ctx_len: int = 64 * 1024,
) -> tuple[list[str], dict[str, str]]:
    """Unpack huikang/sglang-qwen4-cu130 + huikang/cuda-13-0-nvcc and return SGLang launch (args, env)."""
    sglang_bundle_dir = Path(sglang_bundle_dir)
    cuda_bundle_dir = Path(cuda_bundle_dir)
    python_exe = "/opt/sglang/bin/python"

    manifest = json.loads((sglang_bundle_dir / "MANIFEST.json").read_text())
    marker = Path("/opt/sglang/.bundle-sha256")
    stamp = manifest["parts"][-1]["sha256"]
    if not (marker.is_file() and marker.read_text() == stamp):
        parts = [sglang_bundle_dir / p["name"] for p in manifest["parts"]]
        t0 = time.time()
        subprocess.run(f"cat {shlex.join(map(str, parts))} | tar -x -C /", shell=True, check=True)
        marker.write_text(stamp)
        print(f"Unpacked Qwen4 SGLang bundle in {time.time() - t0:.1f}s", flush=True)

    # Patch SGLang so multimodal image requests share cached text prefixes (80%+ coach KV reuse)
    sched_path = Path("/sgl-workspace/sglang/python/sglang/srt/managers/schedule_batch.py")
    if sched_path.is_file():
        doc_line = "sharing across different media while preserving same-media reuse.\n"
        no_salt = "        return  # image pad tokens carry sha256; share text prefixes\n"
        src = sched_path.read_text()
        if no_salt not in src and src.count(doc_line) == 1:
            end = src.index("\n", src.index(doc_line) + len(doc_line)) + 1
            sched_path.write_text(src[:end] + no_salt + src[end:])
            print("Patched SGLang multimodal prefix cache sharing.", flush=True)

    cuda_home = Path("/opt/cuda-13.0")
    if not (cuda_home / "bin/nvcc").is_file():
        subprocess.run(["tar", "-x", "-C", "/opt", "-f", str(cuda_bundle_dir / "cuda.tar.000")], check=True)
    libdir = cuda_home / "lib64"
    if not (libdir / "libcuda.so").exists():
        cands = []
        for d in ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
            cands += sorted(p for p in Path(d).glob("libcuda.so*") if p.is_file())
        if not cands:
            raise RuntimeError("GPU driver libcuda.so not found")
        (libdir / "libcuda.so").symlink_to(cands[0].resolve())

    cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), None)
    assert cxx and shutil.which(cxx.replace("g++", "gcc")), "Host C++ compiler missing"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for name in ("huggingface", "torch", "torchinductor", "triton", "flashinfer", "cuda", "sglang/jit"):
        Path(cache_dir, name).mkdir(parents=True, exist_ok=True)
    env.update({
        "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_HOME": str(cuda_home), "CUDACXX": f"{cuda_home}/bin/nvcc",
        "PATH": f"{cuda_home}/bin:/opt/sglang/bin:" + env.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{cuda_home}/lib64:{cuda_home}/lib:" + env.get("LD_LIBRARY_PATH", ""),
        "CC": cxx.replace("g++", "gcc"), "CXX": cxx, "CUDAHOSTCXX": cxx, "TORCH_CUDA_ARCH_LIST": "12.0",
        "HF_HOME": f"{cache_dir}/huggingface", "XDG_CACHE_HOME": cache_dir,
        "TORCH_HOME": f"{cache_dir}/torch", "CUDA_CACHE_PATH": f"{cache_dir}/cuda",
        "TORCHINDUCTOR_CACHE_DIR": f"{cache_dir}/torchinductor", "TRITON_CACHE_DIR": f"{cache_dir}/triton",
        "FLASHINFER_WORKSPACE_BASE": f"{cache_dir}/flashinfer",
        "SGLANG_CACHE_DIR": f"{cache_dir}/sglang", "SGLANG_JIT_CACHE_DIR": f"{cache_dir}/sglang/jit",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "8", "MAX_JOBS": "8",
    })
    args = [
        python_exe, "-m", "sglang.launch_server",
        "--model-path", str(model_dir),
        "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--trust-remote-code", "--tp", "1",
        "--qsa-indexer-dtype", "fp8_e4m3",
        "--linear-attn-prefill-backend", "flashinfer",
        "--linear-attn-decode-backend", "flashinfer",
        "--mamba-ssm-dtype", "bfloat16",
        "--speculative-algorithm", "NEXTN",
        "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", "4",
        "--reasoning-parser", "qwen4",
        "--context-length", str(ctx_len),
        "--max-running-requests", "2",
        "--watchdog-timeout", "1800",
        "--enable-cache-report",
    ]
    return args, env


def server_healthy(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False
