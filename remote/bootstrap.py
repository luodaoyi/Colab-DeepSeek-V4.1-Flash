#!/usr/bin/env python3
"""Zero-Drive Colab G4 (96GB) Bootstrapper for DeepSeek-V4.1-Flash 748B (2-bit GGUF variants)."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

RESULT_PREFIX = "__COLAB_DS41_RESULT__="
LLAMA_ROOT = Path("/opt/llama.cpp")
XOLOTL_ROOT = Path("/opt/xolotl")
MODEL_ROOT = Path("/content/fast_deepseek")
DEFAULT_ENGRAM_DIR = "/content/drive/MyDrive/DeepSeek-V4.1-Flash/engram"
DEFAULT_DRIVE_CACHE_DIR = "/content/drive/MyDrive/DeepSeek-V4.1-Flash/cache"
SERVER_LOG = Path("/tmp/ds41_server.log")
PROXY_SCRIPT = Path("/tmp/colab_ds41_proxy.py")
PROXY_LOG = Path("/tmp/ds41_proxy.log")
TUNNEL_LOG = Path("/tmp/ds41_tunnel.log")
BOOTSTRAP_STATE_FILE = Path("/tmp/ds41_bootstrap_state.json")
SUPERVISOR_SPEC_FILE = Path("/tmp/ds41_supervisor.json")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
NGROK_BIN = Path("/usr/local/bin/ngrok")

VARIANTS: dict[str, dict[str, Any]] = {
    "abiray-coder-uncensored-iq2xxs": {
        "engine": "xolotl",
        "repo": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF",
        "display_model": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF",
        "model_spec": "192专家剪枝 (7,680总专家) · IQ2_XXS (67.2G 全显存) · 无审查 · 103G 满血Engram",
        "shards": [
            "DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf",
        ],
        "shard6_name": "DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf",
        "dspark_repo": "IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored",
        "dspark_file": "V41-MTP-Vision-1017.Q2_K.gguf",
        "tokenizer_repo": "IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored",
        "total_experts": 7680,
        "omit_rank": True,
        "default_arena_gib": 0,
        "full_engram_supported": True,
    },
    "xolotl-xq-v4-uncensored": {
        "engine": "xolotl",
        "repo": "IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored",
        "display_model": "IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored",
        "model_spec": "384全专家 (15,360总专家) · XQ-V4 (151.8G) · 无审查 · 103G 满血Engram",
        "total_experts": 15360,
        "parts": [f"v4/V41-XQ-1017-v4.gguf.part-{i:02d}-of-16" for i in range(1, 17)],
        "extra_files": [
            "v4/reassemble.sh",
            "v4/SHA256SUMS",
            "v4/rank-1017-v4.bin",
            "v4/V41-XQ-1017-v4.gguf.experts.json",
        ],
        "fast_files": [
            "v4-fast/SHA256SUMS",
            "v4-fast/V41-XQ-1017-v4.fast.list",
            "v4-fast/V41-XQ-1017-v4.mxfp4-q3k.q2k.im.x41s",
            "v4-fast/V41-XQ-1017-v4.mxfp4-q3k.q2k.im.x41s.g10d143",
            "v4-fast/V41-XQ-1017-v4.mxfp4-q3k.q2k.im.x41s.g10d42",
            "v4-fast/V41-XQ-1017-v4.mxfp4-q3k.q2k.im.x41s.g143d10",
            "v4-fast/V41-XQ-1017-v4.mxfp4-q3k.q2k.im.x41s.g42d10",
        ],
        "dspark_file": "V41-MTP-Vision-1017.Q2_K.gguf",
        "engram_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "engram_files": [
            "model-00047-of-00048.safetensors",
            "model-00048-of-00048.safetensors",
            "model.safetensors.index.json",
            "config.json",
        ],
        "full_engram_supported": True,
    },
    "abiray-gsq-iq2xxs": {
        "engine": "llama.cpp",
        "repo": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF",
        "hf_prefix": "",
        "shards": [
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00005-of-00006.gguf",
        ],
        "mmproj_file": "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
        "hybrid_offload": True,
        "full_engram_supported": False,
    },
    "ista-coder-iq2xxs": {
        "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
        "hf_prefix": "IQ2_XXS/",
        "shards": [
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf",
        ],
        "engram_file": "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
        "mmproj_file": "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
        "hybrid_offload": False,
        "full_engram_supported": True,
    },
    "unsloth-ud-iq2xxs": {
        "repo": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "hf_prefix": "UD-IQ2_XXS/",
        "shards": [
            "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00002-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00003-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00004-of-00006.gguf",
            "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00005-of-00006.gguf",
        ],
        "mmproj_file": "mmproj-BF16.gguf",
        "hybrid_offload": True,
        "full_engram_supported": False,
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def write_bootstrap_state(phase: str, detail: str, extra: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {
        "phase": phase,
        "detail": detail,
        "updated_at": time.time(),
    }
    if extra:
        payload.update(extra)
    tmp = BOOTSTRAP_STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(BOOTSTRAP_STATE_FILE)


def is_drive_mounted() -> bool:
    return (
        os.path.ismount("/content/drive")
        or os.path.ismount("/content/drive/MyDrive")
        or Path("/content/drive/MyDrive").is_dir()
    )


def get_drive_cache_dir(cfg: dict[str, Any]) -> Path | None:
    if not is_drive_mounted():
        return None
    raw = str(cfg.get("drive_cache_dir") or DEFAULT_DRIVE_CACHE_DIR).strip() or DEFAULT_DRIVE_CACHE_DIR
    return Path(raw)


def fast_copy_file(src: Path, dst: Path, label: str = "") -> bool:
    if not (src.exists() and src.is_file()):
        return False
    src_size = src.stat().st_size
    if dst.exists() and not dst.is_symlink() and dst.stat().st_size == src_size:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tag = label or dst.name
    log(f"Copying {tag} from/to Drive ({src_size / (1024 ** 3):.2f} GiB)...")
    t0 = time.time()
    buf_size = 4 * 1024 * 1024
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        while True:
            chunk = fin.read(buf_size)
            if not chunk:
                break
            fout.write(chunk)
    tmp.replace(dst)
    dt = max(0.1, time.time() - t0)
    log(f"Copied {tag} in {dt:.1f}s ({(src_size / (1024 ** 2)) / dt:.0f} MB/s)")
    return True


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, capture_output=True, check=check)


def http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> Any:
    req_headers = {"User-Agent": "colab-ds41-launcher/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "colab-ds41-launcher/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    tmp.replace(dest)


def kill_existing_processes() -> None:
    for pat in ("ds41_generate", "serve_ds41.py", "llama-server", "colab_ds41_proxy.py", "cloudflared tunnel", "ngrok http"):
        subprocess.run(["pkill", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)


def detect_gpu_and_cuda() -> tuple[str, str]:
    res = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)
    gpu_info = res.stdout.strip().replace("\n", "; ") if res.returncode == 0 else "Unknown GPU"
    full = run_cmd(["nvidia-smi"], check=False)
    cuda_ver = "12.8"
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", full.stdout or "")
    if m and (int(m.group(1)), int(m.group(2))) >= (13, 5):
        cuda_ver = "13.5"
    return gpu_info, cuda_ver


def ensure_aria2() -> None:
    if shutil.which("aria2c"):
        return
    log("Installing aria2...")
    subprocess.run(
        ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2"],
        check=True,
    )


def find_llama_server(root: Path) -> Path | None:
    for p in root.rglob("llama-server"):
        if p.is_file():
            return p
    return None


def install_llama_cpp(cuda_ver: str) -> tuple[Path, Path]:
    releases = http_get_json("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", timeout=30)
    target_rel = None
    for rel in releases:
        tag = str(rel.get("tag_name", ""))
        if re.fullmatch(r"b\d+", tag):
            target_rel = rel
            break
    if not target_rel:
        raise RuntimeError("No matching b<num> llama.cpp release found on GitHub")

    tag = target_rel["tag_name"]
    tag_file = LLAMA_ROOT / ".tag"
    if tag_file.exists() and tag_file.read_text().strip() == f"{tag}:{cuda_ver}":
        existing = find_llama_server(LLAMA_ROOT)
        if existing:
            log(f"Using cached llama.cpp {tag} (CUDA {cuda_ver})")
            return existing, existing.parent

    shutil.rmtree(LLAMA_ROOT, ignore_errors=True)
    LLAMA_ROOT.mkdir(parents=True, exist_ok=True)
    assets = {a["name"]: a["browser_download_url"] for a in target_rel.get("assets", [])}

    chosen_ver = cuda_ver
    llama_name = f"llama-{tag}-bin-ubuntu-cuda-{chosen_ver}-x64.tar.gz"
    if llama_name not in assets:
        chosen_ver = "12.8" if chosen_ver != "12.8" else "13.5"
        llama_name = f"llama-{tag}-bin-ubuntu-cuda-{chosen_ver}-x64.tar.gz"
    if llama_name not in assets:
        candidates = sorted(n for n in assets if n.startswith(f"llama-{tag}-bin-ubuntu-cuda-") and n.endswith("-x64.tar.gz"))
        if not candidates:
            raise RuntimeError(f"Release {tag} has no Ubuntu CUDA x64 binary archive")
        llama_name = candidates[-1]

    cudart_name = f"cudart-llama-{tag}-bin-ubuntu-cuda-{chosen_ver}-x64.tar.gz"
    for name in (llama_name, cudart_name):
        if name not in assets:
            continue
        arc = Path("/tmp") / name
        log(f"Downloading {name}...")
        download_file(assets[name], arc)
        with tarfile.open(arc, "r:gz") as tf:
            tf.extractall(LLAMA_ROOT)
        arc.unlink(missing_ok=True)

    bin_path = find_llama_server(LLAMA_ROOT)
    if not bin_path:
        raise RuntimeError("llama-server binary not found after extraction")
    bin_path.chmod(0o755)
    tag_file.write_text(f"{tag}:{cuda_ver}")
    log(f"Installed llama.cpp {tag} at {bin_path}")
    return bin_path, bin_path.parent


def stage_variant_weights(cfg: dict[str, Any]) -> tuple[Path, Path | None, bool]:
    variant = str(cfg.get("variant", "abiray-gsq-iq2xxs")).strip()
    vision = bool(cfg.get("vision", False))
    full_engram = bool(cfg.get("full_engram", False))
    hf_token = str(cfg.get("hf_token", "")).strip()

    if variant == "custom":
        repo = str(cfg.get("custom_repo", "")).strip()
        quant = str(cfg.get("custom_quant", "IQ2_XXS")).strip().lower()
        if not repo:
            raise RuntimeError("custom_repo is required when variant=custom")
        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None
        tree = http_get_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1", headers=headers, timeout=30)
        ggufs = sorted(str(item["path"]) for item in tree if str(item.get("path", "")).lower().endswith(".gguf"))
        shards = [p for p in ggufs if quant in p.lower() and "mmproj" not in p.lower() and "engram" not in p.lower()]
        if not shards:
            shards = [p for p in ggufs if "mmproj" not in p.lower() and "engram" not in p.lower()]
        if not shards:
            raise RuntimeError(f"No matching .gguf files found in {repo}")
        mmproj_candidates = [p for p in ggufs if "mmproj" in p.lower()]
        spec = {
            "repo": repo,
            "hf_prefix": "",
            "shards": shards,
            "mmproj_file": mmproj_candidates[0] if mmproj_candidates else "",
            "hybrid_offload": True,
            "full_engram_supported": False,
        }
    else:
        spec = VARIANTS.get(variant)
        if not spec:
            raise ValueError(f"Unsupported variant: {variant}")

    dest_dir = MODEL_ROOT / variant
    dest_dir.mkdir(parents=True, exist_ok=True)
    ensure_aria2()

    dl_entries: list[str] = []
    first_shard: Path | None = None
    repo = spec["repo"]
    prefix = spec.get("hf_prefix", "")

    for rel_name in spec["shards"]:
        fname = Path(rel_name).name
        dst = dest_dir / fname
        if first_shard is None:
            first_shard = dst
        if dst.exists() and dst.stat().st_size > 1024 * 1024:
            log(f"Shard ready: {fname} ({dst.stat().st_size / (1024 ** 3):.2f} GiB)")
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{prefix}{rel_name}"
        dl_entries.append(f"{url}\n  dir={dest_dir}\n  out={fname}\n")

    if full_engram and spec.get("full_engram_supported") and spec.get("engram_file"):
        engram_name = spec["engram_file"]
        edst = dest_dir / engram_name
        if not (edst.exists() and edst.stat().st_size > 1024 * 1024):
            url = f"https://huggingface.co/{repo}/resolve/main/{engram_name}"
            dl_entries.append(f"{url}\n  dir={dest_dir}\n  out={engram_name}\n")

    mmproj_path: Path | None = None
    if vision and spec.get("mmproj_file"):
        mfile = spec["mmproj_file"]
        mname = Path(mfile).name
        mmproj_path = dest_dir / mname
        if not (mmproj_path.exists() and mmproj_path.stat().st_size > 1024 * 1024):
            url = f"https://huggingface.co/{repo}/resolve/main/{mfile}"
            dl_entries.append(f"{url}\n  dir={dest_dir}\n  out={mname}\n")

    if dl_entries:
        dl_list = Path("/tmp/ds41_aria2.txt")
        dl_list.write_text("".join(dl_entries), encoding="utf-8")
        cmd = [
            "aria2c",
            "-i", str(dl_list),
            "-j", "4",
            "-x", "16",
            "-s", "16",
            "-k", "16M",
            "--file-allocation=none",
            "--continue=true",
            "--console-log-level=warn",
            "--summary-interval=15",
        ]
        if hf_token:
            cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
        log(f"Downloading {len(dl_entries)} file(s) for {variant} from {repo}...")
        t0 = time.time()
        subprocess.run(cmd, check=True)
        log(f"Weights ready in {time.time() - t0:.1f}s.")

    assert first_shard is not None
    return first_shard, mmproj_path, bool(spec.get("hybrid_offload", True))


def build_llama_supervisor_spec(
    llama_bin: Path,
    lib_dir: Path,
    first_shard: Path,
    mmproj_path: Path | None,
    hybrid_offload: bool,
    cfg: dict[str, Any],
    backend_port: int,
) -> dict[str, Any]:
    ctx_size = int(cfg.get("ctx_size", 1048576))
    alias = str(cfg.get("model_alias", "DeepSeek-V4.1-Flash")).strip() or "DeepSeek-V4.1-Flash"
    cmd = [
        str(llama_bin),
        "--model", str(first_shard),
        "--alias", alias,
        "--host", "127.0.0.1",
        "--port", str(backend_port),
        "--ctx-size", str(ctx_size),
        "-ngl", "99",
        "--jinja",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "-b", "2048",
        "-ub", "512",
        "-t", "24",
    ]
    if hybrid_offload:
        cmd.extend(["-ot", r"blk\.(2[6-9]|3[0-9])\.ffn_.*_exps\.=CPU"])
    if mmproj_path and mmproj_path.exists():
        cmd.extend(["--mmproj", str(mmproj_path)])

    env_overrides = {
        "LD_LIBRARY_PATH": f"{lib_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}",
    }
    spec = {
        "engine": "llama.cpp",
        "cmd": cmd,
        "env_overrides": env_overrides,
        "log_path": str(SERVER_LOG),
        "backend_port": backend_port,
        "health_path": "/health",
        "kill_patterns": ["llama-server"],
        "meta": {
            "ctx_size": ctx_size,
            "hybrid_offload": hybrid_offload,
            "vision": bool(mmproj_path and mmproj_path.exists()),
        },
    }
    SUPERVISOR_SPEC_FILE.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


def run_aria2(entries: list[str], hf_token: str = "", label: str = "files") -> None:
    if not entries:
        return
    ensure_aria2()
    dl_list = Path("/tmp/ds41_aria2.txt")
    dl_list.write_text("".join(entries), encoding="utf-8")
    cmd = [
        "aria2c",
        "-i", str(dl_list),
        "-j", "4",
        "-x", "16",
        "-s", "16",
        "-k", "16M",
        "--file-allocation=none",
        "--continue=true",
        "--console-log-level=warn",
        "--summary-interval=15",
    ]
    if hf_token:
        cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
    log(f"Downloading {len(entries)} {label} via aria2c...")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    log(f"Downloaded {label} in {time.time() - t0:.1f}s.")


def detect_cuda_arch() -> str:
    res = run_cmd(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], check=False)
    cap = (res.stdout or "").strip().splitlines()[0].strip() if res.returncode == 0 and res.stdout.strip() else ""
    m = re.match(r"^(\d+)\.(\d+)$", cap)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return "89"


def patch_xolotl_engram_iq4nl() -> bool:
    cpp = XOLOTL_ROOT / "tools" / "v41" / "engine" / "ds41_engram.cpp"
    if not cpp.exists():
        return False
    text = cpp.read_text(encoding="utf-8")
    marker = "if (ggufs.empty() || !open_gguf(ggufs, err)) return false;"
    if marker in text:
        return False
    pattern = re.compile(r"if\s*\(q6k\)\s*\{\s*\n(\s*)if\s*\(!open_q6k\(dirs,\s*err\)\)\s*return\s+false;", re.MULTILINE)
    m = pattern.search(text)
    if not m:
        return False
    indent = m.group(1)
    replacement = f"if (q6k) {{\n{indent}if (!open_q6k(dirs, err)) {{\n{indent}    {marker}\n{indent}}}"
    new_text = text[:m.start()] + replacement + text[m.end():]
    cpp.write_text(new_text, encoding="utf-8")
    log("Patched ds41_engram.cpp to fall back from open_q6k to open_gguf for IQ4_NL per_layer_token_embd.")
    return True


def patch_xolotl_mmq_iq1m_layout() -> bool:
    changed = False
    mmq = XOLOTL_ROOT / "third_party" / "llama.cpp" / "ggml" / "src" / "ggml-cuda" / "mmq.cuh"
    if mmq.exists():
        text = mmq.read_text(encoding="utf-8")
        anchor = "        case GGML_TYPE_IQ2_XXS:\n        case GGML_TYPE_IQ2_XS:\n        case GGML_TYPE_IQ2_S:"
        if "case GGML_TYPE_IQ1_M:" not in text and anchor in text:
            mmq.write_text(text.replace(anchor, "        case GGML_TYPE_IQ1_M:\n" + anchor, 1), encoding="utf-8")
            log("Patched ggml-cuda/mmq.cuh to add GGML_TYPE_IQ1_M layout mapping.")
            changed = True

    overlay_cmake = XOLOTL_ROOT / "cmake" / "strata_ggml_iq1m_overlay.cmake"
    if overlay_cmake.exists():
        ctxt = overlay_cmake.read_text(encoding="utf-8")
        old_block = (
            '  _q1_edit(_m BEFORE "        case GGML_TYPE_IQ2_XXS:\\n        case GGML_TYPE_IQ2_XS:\\n        case GGML_TYPE_IQ2_S:\\n"\n'
            '    "        case GGML_TYPE_IQ1_M:\\n")'
        )
        if "_has_iq1m_layout" not in ctxt and old_block in ctxt:
            new_block = (
                '  string(FIND "${_m}" "case GGML_TYPE_IQ1_M:" _has_iq1m_layout)\n'
                '  if(_has_iq1m_layout EQUAL -1)\n'
                f"  {old_block}\n"
                "  endif()"
            )
            overlay_cmake.write_text(ctxt.replace(old_block, new_block, 1), encoding="utf-8")
            changed = True

    return changed


def install_xolotl(cfg: dict[str, Any] | None = None) -> Path:
    exe = XOLOTL_ROOT / "build-xolotl" / "ds41_generate"
    if exe.exists() and os.access(exe, os.X_OK):
        engram_patched = patch_xolotl_engram_iq4nl()
        mmq_patched = patch_xolotl_mmq_iq1m_layout()
        if engram_patched or mmq_patched:
            log("Rebuilding ds41_generate incrementally after source patch...")
            subprocess.run(["ninja", "-C", "build-xolotl", "ds41_generate"], cwd=str(XOLOTL_ROOT), check=True)
        else:
            log(f"Using cached Xolotl engine at {exe}")
        return exe

    if not (XOLOTL_ROOT / ".git").exists():
        shutil.rmtree(XOLOTL_ROOT, ignore_errors=True)
        log("Cloning Indras-Mirror/Xolotl...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Indras-Mirror/Xolotl.git", str(XOLOTL_ROOT)], check=True)

    drive_cache = get_drive_cache_dir(cfg or {})
    if drive_cache is not None:
        drive_exe = drive_cache / "bin" / "ds41_generate"
        if drive_exe.exists() and drive_exe.stat().st_size > 1024 * 1024:
            if fast_copy_file(drive_exe, exe, "cached ds41_generate"):
                exe.chmod(0o755)
                log(f"Restored prebuilt Xolotl engine from Drive: {exe}")
                return exe

    patch_xolotl_engram_iq4nl()

    llama_dir = XOLOTL_ROOT / "third_party" / "llama.cpp"
    if not llama_dir.exists():
        log("Fetching Xolotl llama.cpp dependency...")
        subprocess.run(["bash", "tools/xolotl/fetch-llama.sh"], cwd=str(XOLOTL_ROOT), check=True)

    patch_xolotl_mmq_iq1m_layout()

    arch = detect_cuda_arch()
    candidates = [arch] if arch == "89" else [arch, "89"]
    last_err: Exception | None = None
    for target_arch in candidates:
        build_dir = XOLOTL_ROOT / "build-xolotl"
        shutil.rmtree(build_dir, ignore_errors=True)
        log(f"Building Xolotl ds41_generate (CMAKE_CUDA_ARCHITECTURES={target_arch})...")
        try:
            subprocess.run(
                [
                    "cmake", "-S", ".", "-B", "build-xolotl", "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DSTRATA_ENABLE_CUDA=ON",
                    "-DSTRATA_GGML_CUDA=ON",
                    "-DSTRATA_MMQ_KQUANTS=ON",
                    f"-DCMAKE_CUDA_ARCHITECTURES={target_arch}",
                    f"-DSTRATA_GGML_DIR={llama_dir}",
                    "-DSTRATA_DSV41_FQ_OP=ON",
                    "-DSTRATA_DSV41_HC_MIX=ON",
                ],
                cwd=str(XOLOTL_ROOT),
                check=True,
            )
            subprocess.run(["ninja", "-C", "build-xolotl", "ds41_generate"], cwd=str(XOLOTL_ROOT), check=True)
            if exe.exists():
                exe.chmod(0o755)
                log(f"Built Xolotl ds41_generate at {exe}")
                return exe
        except Exception as exc:
            last_err = exc
            log(f"Xolotl build failed for arch={target_arch}: {exc}")

    raise RuntimeError(f"Failed to build Xolotl ds41_generate: {last_err}")


def download_xolotl_v4(cfg: dict[str, Any]) -> Path:
    spec = VARIANTS["xolotl-xq-v4-uncensored"]
    repo = spec["repo"]
    hf_token = str(cfg.get("hf_token", "")).strip()
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None
    model_dir = MODEL_ROOT / "xolotl-xq-v4-uncensored"
    v4_dir = model_dir / "v4"
    tok_dir = model_dir / "tokenizer"
    v4_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    joined = v4_dir / "V41-XQ-1017-v4.gguf"
    dl_entries: list[str] = []

    if not (joined.exists() and joined.stat().st_size > 100 * 1024 ** 3):
        for rel in [*spec["parts"], *spec["extra_files"]]:
            dst = model_dir / rel
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
            dl_entries.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")
    else:
        for rel in spec["extra_files"]:
            dst = model_dir / rel
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
            dl_entries.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")
        log(f"Model ready: {joined} ({joined.stat().st_size / (1024 ** 3):.2f} GiB)")

    tree = http_get_json(f"https://huggingface.co/api/models/{repo}/tree/main/tokenizer", headers=headers, timeout=30)
    for item in tree:
        rel = str(item.get("path", ""))
        if not rel or item.get("type") != "file":
            continue
        dst = model_dir / rel
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
        dl_entries.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")

    if cfg.get("dspark", True) and spec.get("dspark_file"):
        dfile = spec["dspark_file"]
        ddst = model_dir / dfile
        if not (ddst.exists() and ddst.stat().st_size > 1024 * 1024):
            url = f"https://huggingface.co/{repo}/resolve/main/{dfile}"
            dl_entries.append(f"{url}\n  dir={model_dir}\n  out={dfile}\n")

    run_aria2(dl_entries, hf_token=hf_token, label="Xolotl XQ-V4 model & tokenizer")

    if not (joined.exists() and joined.stat().st_size > 100 * 1024 ** 3):
        log("Reassembling V41-XQ-1017-v4.gguf (--delete-parts)...")
        subprocess.run(["bash", str(v4_dir / "reassemble.sh"), str(v4_dir), "--delete-parts"], check=True)

    if bool(cfg.get("fast_mode", True)) and spec.get("fast_files"):
        fast_dir = model_dir / "v4-fast"
        fast_dir.mkdir(parents=True, exist_ok=True)
        fast_dl: list[str] = []
        for rel in spec["fast_files"]:
            dst = model_dir / rel
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
            fast_dl.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")
        if fast_dl:
            write_bootstrap_state("downloading_v4_fast", f"正在下载 v4-fast 2-bit shadow 文件 ({len(fast_dl)} 个, 约 37.4 GiB)...")
            run_aria2(fast_dl, hf_token=hf_token, label="Xolotl v4-fast 2-bit shadow (37.4 GiB)")
        else:
            log(f"v4-fast shadow ready: {fast_dir}")

    return model_dir


def download_xolotl_coder_uncensored(cfg: dict[str, Any], engram_path: Path) -> tuple[Path, Path]:
    spec = VARIANTS["abiray-coder-uncensored-iq2xxs"]
    repo = spec["repo"]
    hf_token = str(cfg.get("hf_token", "")).strip()
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None
    model_dir = MODEL_ROOT / "abiray-coder-uncensored-iq2xxs"
    tok_dir = model_dir / "tokenizer"
    model_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    # Free disk space from previous 189 GiB V4/v4-fast weights if needed (keep tokenizer & DSpark)
    free_gib = shutil.disk_usage(MODEL_ROOT).free / (1024 ** 3)
    if free_gib < 80.0:
        old_root = MODEL_ROOT / "xolotl-xq-v4-uncensored"
        for sub in ("v4", "v4-fast"):
            p = old_root / sub
            if p.exists():
                log(f"Freeing disk space: removing old {p} (free={free_gib:.1f} GiB)...")
                shutil.rmtree(p, ignore_errors=True)
        free_gib = shutil.disk_usage(MODEL_ROOT).free / (1024 ** 3)
        log(f"Disk space after cleanup: {free_gib:.1f} GiB free")

    drive_cache = get_drive_cache_dir(cfg)
    drive_variant_dir = (drive_cache / "abiray-coder-uncensored-iq2xxs") if drive_cache is not None else None
    dl_entries: list[str] = []
    first_shard = model_dir / spec["shards"][0]
    for fname in spec["shards"]:
        dst = model_dir / fname
        if dst.exists() and dst.stat().st_size > 1024 * 1024:
            log(f"Coder shard ready: {fname} ({dst.stat().st_size / (1024 ** 3):.2f} GiB)")
            continue
        if drive_variant_dir is not None and fast_copy_file(drive_variant_dir / fname, dst, fname):
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        dl_entries.append(f"{url}\n  dir={model_dir}\n  out={fname}\n")

    # Symlink shard6 to RAM-resident /dev/shm Engram
    shard6_dst = model_dir / spec["shard6_name"]
    if shard6_dst.is_symlink() or shard6_dst.exists():
        if not (shard6_dst.is_symlink() and shard6_dst.resolve() == engram_path.resolve()):
            shard6_dst.unlink(missing_ok=True)
    if not shard6_dst.exists():
        shard6_dst.symlink_to(engram_path)
        log(f"Linked {shard6_dst.name} -> {engram_path}")

    # Reuse tokenizer from Drive or xolotl-xq-v4-uncensored if present, else download
    drive_tok = (drive_variant_dir / "tokenizer") if drive_variant_dir is not None else None
    if drive_tok is not None and drive_tok.exists() and (drive_tok / "vocab.json").exists():
        for f in drive_tok.iterdir():
            if f.is_file() and not (tok_dir / f.name).exists():
                shutil.copy2(f, tok_dir / f.name)
    old_tok = MODEL_ROOT / "xolotl-xq-v4-uncensored" / "tokenizer"
    if old_tok.exists() and (old_tok / "vocab.json").exists():
        for f in old_tok.iterdir():
            if f.is_file() and not (tok_dir / f.name).exists():
                shutil.copy2(f, tok_dir / f.name)
    if not (tok_dir / "vocab.json").exists():
        tok_repo = spec["tokenizer_repo"]
        tree = http_get_json(f"https://huggingface.co/api/models/{tok_repo}/tree/main/tokenizer", headers=headers, timeout=30)
        for item in tree:
            rel = str(item.get("path", ""))
            if not rel or item.get("type") != "file":
                continue
            dst = model_dir / rel
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{tok_repo}/resolve/main/{rel}"
            dl_entries.append(f"{url}\n  dir={dst.parent}\n  out={dst.name}\n")

    # Reuse DSpark sidecar from Drive or xolotl-xq-v4-uncensored if present, else download
    if cfg.get("dspark", True) and spec.get("dspark_file"):
        dfile = spec["dspark_file"]
        ddst = model_dir / dfile
        old_d = MODEL_ROOT / "xolotl-xq-v4-uncensored" / dfile
        drive_d = (drive_variant_dir / dfile) if drive_variant_dir is not None else None
        if not (ddst.exists() and ddst.stat().st_size > 1024 * 1024):
            if drive_d is not None and drive_d.exists() and fast_copy_file(drive_d, ddst, dfile):
                pass
            elif old_d.exists() and old_d.stat().st_size > 1024 * 1024:
                shutil.move(str(old_d), str(ddst))
                log(f"Reused DSpark sidecar: {ddst}")
            else:
                url = f"https://huggingface.co/{spec['dspark_repo']}/resolve/main/{dfile}"
                dl_entries.append(f"{url}\n  dir={model_dir}\n  out={dfile}\n")

    if dl_entries:
        write_bootstrap_state("downloading_model", f"正在下载 Abiray Uncensored Coder ({len(dl_entries)} 个文件, 67.2 GiB 全显存版)...")
        run_aria2(dl_entries, hf_token=hf_token, label="Abiray Uncensored GSQ-RCO-Coder (67.2 GiB)")

    return model_dir, first_shard


ENGRAM_HTTPFS_SOURCE = r'''#!/usr/bin/env python3
"""Read-only HTTP-Range FUSE filesystem for full 203 GB DeepSeek-V4.1-Flash FP8 Engram tables."""

from __future__ import annotations

import errno
import os
import stat
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import urllib3
from fuse import FUSE, FuseOSError, LoggingMixIn, Operations

BLOCK_SIZE = 65536
MAX_CACHE_BLOCKS = 32768  # ~2 GiB LRU cache


class RemoteFile:
    def __init__(self, orig_url: str, hf_token: str, http: urllib3.PoolManager) -> None:
        self.orig_url = orig_url
        self.hf_token = hf_token
        self.http = http
        self.lock = threading.Lock()
        self.resolved_url = orig_url
        self.size = 0
        self._resolve()

    def _headers(self, for_hf: bool) -> dict[str, str]:
        h = {"User-Agent": "colab-engram-httpfs/1.0"}
        if for_hf and self.hf_token:
            h["Authorization"] = f"Bearer {self.hf_token}"
        return h

    def _resolve(self) -> None:
        resp = self.http.request("HEAD", self.orig_url, headers=self._headers(True), redirect=True, timeout=30.0)
        if resp.status >= 400:
            raise RuntimeError(f"HEAD {self.orig_url} failed: HTTP {resp.status}")
        self.resolved_url = resp.geturl() or self.orig_url
        cl = resp.headers.get("Content-Length")
        if not cl:
            raise RuntimeError(f"HEAD {self.orig_url} missing Content-Length")
        self.size = int(cl)

    def fetch_block(self, block_idx: int) -> bytes:
        start = block_idx * BLOCK_SIZE
        if start >= self.size:
            return b""
        end = min(self.size - 1, start + BLOCK_SIZE - 1)
        range_hdr = f"bytes={start}-{end}"
        for attempt in range(4):
            url = self.resolved_url
            is_hf = "huggingface.co" in url
            hdrs = self._headers(is_hf)
            hdrs["Range"] = range_hdr
            resp = self.http.request("GET", url, headers=hdrs, redirect=True, timeout=30.0)
            if resp.status in (200, 206):
                return resp.data
            if resp.status in (401, 403, 410) and attempt < 3:
                with self.lock:
                    self._resolve()
                continue
            time.sleep(0.2 * (attempt + 1))
        raise FuseOSError(errno.EIO)


class EngramHttpFS(LoggingMixIn, Operations):
    def __init__(self, meta_dir: Path, hf_token: str, repo: str, large_files: list[str]) -> None:
        self.meta_dir = meta_dir
        self.http = urllib3.PoolManager(
            num_pools=8,
            maxsize=32,
            retries=urllib3.Retry(total=4, backoff_factor=0.25, status_forcelist=[429, 500, 502, 503, 504]),
        )
        self.remote_files: dict[str, RemoteFile] = {}
        for fname in large_files:
            url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
            self.remote_files[f"/{fname}"] = RemoteFile(url, hf_token, self.http)
        self.local_files: dict[str, Path] = {}
        for p in meta_dir.iterdir():
            if p.is_file():
                self.local_files[f"/{p.name}"] = p
        self.cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self.cache_lock = threading.Lock()
        self.inflight: dict[tuple[str, int], threading.Event] = {}

    def getattr(self, path: str, fh=None):
        if path == "/":
            return {"st_mode": stat.S_IFDIR | 0o555, "st_nlink": 2}
        if path in self.local_files:
            st = self.local_files[path].stat()
            return {"st_mode": stat.S_IFREG | 0o444, "st_nlink": 1, "st_size": st.st_size, "st_mtime": st.st_mtime}
        if path in self.remote_files:
            return {"st_mode": stat.S_IFREG | 0o444, "st_nlink": 1, "st_size": self.remote_files[path].size}
        raise FuseOSError(errno.ENOENT)

    def readdir(self, path: str, fh):
        if path != "/":
            raise FuseOSError(errno.ENOENT)
        entries = [".", ".."]
        entries.extend(k.lstrip("/") for k in self.local_files)
        entries.extend(k.lstrip("/") for k in self.remote_files)
        return entries

    def open(self, path: str, flags):
        if path not in self.local_files and path not in self.remote_files:
            raise FuseOSError(errno.ENOENT)
        if (flags & os.O_ACCMODE) != os.O_RDONLY:
            raise FuseOSError(errno.EACCES)
        return 0

    def _read_block(self, path: str, block_idx: int) -> bytes:
        key = (path, block_idx)
        while True:
            with self.cache_lock:
                cached = self.cache.get(key)
                if cached is not None:
                    self.cache.move_to_end(key)
                    return cached
                ev = self.inflight.get(key)
                if ev is None:
                    ev = threading.Event()
                    self.inflight[key] = ev
                    owner = True
                    break
                owner = False
            ev.wait(timeout=30.0)

        if owner:
            try:
                data = self.remote_files[path].fetch_block(block_idx)
                with self.cache_lock:
                    self.cache[key] = data
                    self.cache.move_to_end(key)
                    while len(self.cache) > MAX_CACHE_BLOCKS:
                        self.cache.popitem(last=False)
                return data
            finally:
                with self.cache_lock:
                    done_ev = self.inflight.pop(key, None)
                    if done_ev is not None:
                        done_ev.set()
        return b""

    def read(self, path: str, size: int, offset: int, fh) -> bytes:
        if path in self.local_files:
            with open(self.local_files[path], "rb") as f:
                f.seek(offset)
                return f.read(size)
        rf = self.remote_files.get(path)
        if rf is None:
            raise FuseOSError(errno.ENOENT)
        if offset >= rf.size or size <= 0:
            return b""
        end = min(rf.size, offset + size)
        out = bytearray()
        cur = offset
        while cur < end:
            bidx = cur // BLOCK_SIZE
            boff = cur % BLOCK_SIZE
            blk = self._read_block(path, bidx)
            if not blk:
                break
            take = min(end - cur, len(blk) - boff)
            if take <= 0:
                break
            out.extend(blk[boff:boff + take])
            cur += take
        return bytes(out)


if __name__ == "__main__":
    mountpoint = sys.argv[1]
    meta_dir = Path(sys.argv[2])
    repo = sys.argv[3]
    hf_token = os.environ.get("HF_TOKEN", "")
    large_files = ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]
    FUSE(EngramHttpFS(meta_dir, hf_token, repo, large_files), mountpoint, nothreads=False, foreground=False, ro=True)
'''


def _engram_mount_healthy(mount_dir: Path) -> bool:
    if not os.path.ismount(mount_dir):
        return False
    probe = mount_dir / "model-00047-of-00048.safetensors"
    try:
        return probe.exists() and probe.stat().st_size > 50 * 1024 ** 3
    except Exception:
        return False


def ensure_engram_dir(cfg: dict[str, Any]) -> Path:
    spec = VARIANTS["xolotl-xq-v4-uncensored"]
    engram_mode = str(cfg.get("engram_mode", "iq4nl-ram")).strip().lower() or "iq4nl-ram"
    hf_token = str(cfg.get("hf_token", "")).strip()
    repo = spec["engram_repo"]

    if engram_mode == "iq4nl-ram":
        httpfs_mount = Path("/content/engram_hf_fs")
        if os.path.ismount(httpfs_mount):
            subprocess.run(["fusermount", "-u", "-z", str(httpfs_mount)], check=False)

        shm_dir = Path("/dev/shm")
        shm_total = shutil.disk_usage(shm_dir).total
        if shm_total < 108 * 1024 ** 3:
            log("Expanding /dev/shm to 112G for RAM-resident 103 GiB IQ4_NL Engram...")
            subprocess.run(["mount", "-o", "remount,size=112G", str(shm_dir)], check=True)
            shm_total = shutil.disk_usage(shm_dir).total
            if shm_total < 108 * 1024 ** 3:
                raise RuntimeError(f"/dev/shm remount size too small: {shm_total / (1024 ** 3):.1f} GiB")

        engram_file = shm_dir / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
        if engram_file.exists() and engram_file.stat().st_size > 100 * 1024 ** 3:
            log(f"RAM Engram ready: {engram_file} ({engram_file.stat().st_size / (1024 ** 3):.2f} GiB)")
            return engram_file

        drive_cache = get_drive_cache_dir(cfg)
        drive_candidates = []
        if drive_cache is not None:
            drive_candidates.append(drive_cache / "engram" / engram_file.name)
        cfg_engram = Path(str(cfg.get("engram_dir") or DEFAULT_ENGRAM_DIR).strip() or DEFAULT_ENGRAM_DIR)
        if is_drive_mounted():
            drive_candidates.append(cfg_engram / engram_file.name)
        for cand in drive_candidates:
            if cand.exists() and cand.stat().st_size > 100 * 1024 ** 3:
                if fast_copy_file(cand, engram_file, "103 GiB IQ4_NL Engram -> /dev/shm"):
                    return engram_file

        url = "https://huggingface.co/Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF/resolve/main/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
        run_aria2(
            [f"{url}\n  dir={shm_dir}\n  out={engram_file.name}\n"],
            hf_token=hf_token,
            label="IQ4_NL Full Engram (103 GiB -> /dev/shm)",
        )
        return engram_file

    if engram_mode == "hf-httpfs":
        mount_dir = Path("/content/engram_hf_fs")
        if _engram_mount_healthy(mount_dir):
            log(f"Reusing healthy HTTP-Range Engram FUSE mount at {mount_dir}")
            return mount_dir

        if os.path.ismount(mount_dir):
            subprocess.run(["fusermount", "-u", "-z", str(mount_dir)], check=False)

        meta_dir = Path("/tmp/engram_meta")
        meta_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("model.safetensors.index.json", "config.json"):
            dst = meta_dir / fname
            if not (dst.exists() and dst.stat().st_size > 0):
                url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
                log(f"Fetching Engram metadata {fname}...")
                download_file(url, dst)

        if not shutil.which("fusermount"):
            log("Installing fuse + libfuse2...")
            subprocess.run(
                ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fuse libfuse2"],
                check=True,
            )
        try:
            subprocess.run([sys.executable, "-c", "import fuse, urllib3"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            log("Installing fusepy + urllib3...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fusepy", "urllib3"], check=True)

        mount_dir.mkdir(parents=True, exist_ok=True)
        fs_script = Path("/tmp/colab_engram_httpfs.py")
        fs_script.write_text(ENGRAM_HTTPFS_SOURCE, encoding="utf-8")
        fs_script.chmod(0o755)

        env = os.environ.copy()
        if hf_token:
            env["HF_TOKEN"] = hf_token
        log_f = open("/tmp/engram_httpfs.log", "w", encoding="utf-8")
        log(f"Mounting 203 GB FP8 Engram via HTTP-Range FUSE at {mount_dir}...")
        subprocess.run(
            [sys.executable, str(fs_script), str(mount_dir), str(meta_dir), repo],
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            check=True,
        )
        deadline = time.time() + 25
        while time.time() < deadline:
            if _engram_mount_healthy(mount_dir):
                s47 = (mount_dir / "model-00047-of-00048.safetensors").stat().st_size / (1024 ** 3)
                s48 = (mount_dir / "model-00048-of-00048.safetensors").stat().st_size / (1024 ** 3)
                with open(mount_dir / "model-00047-of-00048.safetensors", "rb") as f:
                    hdr = f.read(8)
                if len(hdr) == 8:
                    log(f"Engram HTTP-FUSE ready: shard47={s47:.2f} GiB, shard48={s48:.2f} GiB")
                    return mount_dir
            time.sleep(0.5)
        tail = Path("/tmp/engram_httpfs.log").read_text(errors="replace")[-1000:]
        raise RuntimeError(f"Timed out waiting for Engram HTTP-FUSE mount:\n{tail}")

    engram_dir = Path(str(cfg.get("engram_dir") or DEFAULT_ENGRAM_DIR).strip() or DEFAULT_ENGRAM_DIR)
    engram_str = str(engram_dir)
    if engram_str.startswith("/content/drive"):
        drive_root = Path("/content/drive")
        mydrive = drive_root / "MyDrive"
        if not (os.path.ismount(drive_root) or os.path.ismount(mydrive)):
            raise RuntimeError(
                "Google Drive is not mounted at /content/drive. "
                "Use engram_mode='hf-httpfs' or mount Google Drive first."
            )

    engram_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(engram_dir).free / (1024 ** 3)
    existing_engram = all((engram_dir / f).exists() and (engram_dir / f).stat().st_size > 0 for f in spec["engram_files"])
    if not existing_engram and free_gib < 210:
        raise RuntimeError(f"Insufficient free space at {engram_dir} ({free_gib:.1f} GiB free, need >= 210 GiB for full Engram).")

    dl_entries: list[str] = []
    for fname in spec["engram_files"]:
        dst = engram_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        dl_entries.append(f"{url}\n  dir={engram_dir}\n  out={fname}\n")
    run_aria2(dl_entries, hf_token=hf_token, label="Full FP8 Engram tables (203 GB)")
    return engram_dir


def build_xolotl_supervisor_spec(
    cfg: dict[str, Any],
    model_dir: Path,
    engram_dir: Path,
    backend_port: int,
    variant: str = "xolotl-xq-v4-uncensored",
    model_path: Path | None = None,
) -> dict[str, Any]:
    spec_def = VARIANTS.get(variant, VARIANTS["xolotl-xq-v4-uncensored"])
    is_coder = variant == "abiray-coder-uncensored-iq2xxs"
    ctx_size = int(cfg.get("ctx_size", 1048576))
    alias = str(cfg.get("model_alias", "DeepSeek-V4.1-Flash")).strip() or "DeepSeek-V4.1-Flash"
    total_ram_gib = 176.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_ram_gib = int(line.split()[1]) / (1024 * 1024)
                break
    except Exception:
        pass
    shm_used_gib = 0.0
    try:
        if Path("/dev/shm").exists():
            shm_used_gib = shutil.disk_usage("/dev/shm").used / (1024 ** 3)
    except Exception:
        pass

    if is_coder:
        arena_gib = int(cfg.get("arena_gib", 0) or 0)
        prompt_batch = min(4096, int(cfg.get("prompt_batch", 4096) or 4096))
    else:
        req_arena = int(cfg.get("arena_gib", 52) or 52)
        max_safe = max(32, int(total_ram_gib - shm_used_gib - 18))
        arena_gib = max(32, min(req_arena, max_safe))
        prompt_batch = int(cfg.get("prompt_batch", 16384) or 16384)

    v4_dir = model_dir / "v4"
    actual_model_path = model_path if model_path is not None else (v4_dir / "V41-XQ-1017-v4.gguf")
    server_cfg_path = Path("/tmp/xolotl_ds41.json")
    env_map: dict[str, str] = {
        "STRATA_NO_SCOPE": "1",
        "STRATA_NO_LARGEPAGES": "1",
        "STRATA_DENSE_REQUANT": "",
        "STRATA_ATTN_F16_GATHER": "1",
        "STRATA_ENGRAM_THREADS": "16",
        "STRATA_ENGINE_STALL_S": "0",
        "STRATA_SERVE_STEP_MAX": "768",
        "STRATA_SERVE_PASS_BIAS": "0" if is_coder else "1",
        "STRATA_SERVE_KEEP_CACHE": "1",
        "STRATA_SERVE_KEEP_MAX": "131072",
        "STRATA_PRESTAGE_GIB": "1.5",
        "STRATA_PROMPT_BATCH": str(prompt_batch),
    }
    if cfg.get("dspark", True):
        dspark_path = model_dir / "V41-MTP-Vision-1017.Q2_K.gguf"
        if dspark_path.exists():
            env_map["STRATA_SERVE_DSPARK"] = str(dspark_path)

    shadow_str = ""
    if not is_coder and bool(cfg.get("fast_mode", True)):
        fast_dir = model_dir / "v4-fast"
        fast_list_file = fast_dir / "V41-XQ-1017-v4.fast.list"
        if fast_list_file.exists():
            parts = [p.strip() for p in fast_list_file.read_text(encoding="utf-8").strip().split(":") if p.strip()]
            resolved = [str(fast_dir / p) for p in parts if (fast_dir / p).exists()]
            if len(resolved) == len(parts) and resolved:
                shadow_str = ":".join(resolved)
                env_map["XOLOTL_SHADOW"] = shadow_str
                env_map["STRATA_SHADOW"] = shadow_str
                log(f"v4-fast 2-bit shadow enabled ({len(resolved)} files)")
            else:
                log("Warning: v4-fast list incomplete; starting without shadow")

    engine_args = [
        "-m", str(actual_model_path),
        "--backend", "cuda",
        "--experts", "gpu",
        "--engram", str(engram_dir),
        "--ctx", str(ctx_size),
        "--stop", "1",
        "--kv-fp4",
        "--route-bias", "0.0" if is_coder else "0.5",
        "--route-bias-file", "0.0" if is_coder else "0.3",
        "--arena-gib", str(arena_gib),
        "--prompt-batch", str(prompt_batch),
    ]
    if not spec_def.get("omit_rank"):
        engine_args.extend(["--arena-adapt", "--rank", str(v4_dir / "rank-1017-v4.bin")])

    xolotl_cfg = {
        "exe": str(XOLOTL_ROOT / "tools" / "v41" / "serve" / "ds41-engine.sh"),
        "cwd": str(XOLOTL_ROOT),
        "args": engine_args,
        "tokenizer": str(model_dir / "tokenizer"),
        "model_name": alias,
        "log": str(SERVER_LOG),
        "port": backend_port,
        "gpu": 0,
        "sampling": {"temperature": 1, "top_p": 0.95},
        "reasoning_budget_tokens": 65536,
        "engine_silence_s": 0,
        "env": env_map,
    }
    server_cfg_path.write_text(json.dumps(xolotl_cfg, indent=2), encoding="utf-8")

    env_overrides = {
        "STRATA_ENGINE_STALL_S": "0",
        "STRATA_STREAM_WRITE_TIMEOUT_S": "0",
    }
    if shadow_str:
        env_overrides["XOLOTL_SHADOW"] = shadow_str
        env_overrides["STRATA_SHADOW"] = shadow_str

    spec = {
        "engine": "xolotl",
        "cmd": [
            sys.executable, "-u",
            str(XOLOTL_ROOT / "tools" / "v41" / "serve" / "serve_ds41.py"),
            "--engine", "strata",
            "--config", str(server_cfg_path),
            "--host", "127.0.0.1",
            "--port", str(backend_port),
            "--no-api-key",
        ],
        "env_overrides": env_overrides,
        "log_path": str(SERVER_LOG),
        "backend_port": backend_port,
        "health_path": "/v1/models",
        "kill_patterns": ["ds41_generate", "serve_ds41.py"],
        "meta": {
            "variant": variant,
            "repo": spec_def.get("display_model") or spec_def.get("repo", ""),
            "model_spec": spec_def.get("model_spec", ""),
            "total_experts": int(spec_def.get("total_experts", 15360)),
            "ctx_size": ctx_size,
            "arena_gib": arena_gib,
            "prompt_batch": prompt_batch,
            "fast_mode": bool(shadow_str),
            "dspark": bool(env_map.get("STRATA_SERVE_DSPARK")),
        },
    }
    SUPERVISOR_SPEC_FILE.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    log(f"Supervisor spec written (variant={variant}, ctx={ctx_size}, arena_gib={arena_gib}, prompt_batch={prompt_batch}, fast_mode={bool(shadow_str)}, dspark={bool(env_map.get('STRATA_SERVE_DSPARK'))})")
    return spec


PROXY_SOURCE = r'''#!/usr/bin/env python3
"""Authenticated proxy + native DeepSeek-V4.1-Flash / Xolotl SSE telemetry dashboard."""

import hashlib
import hmac
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

LISTEN_PORT = int(sys.argv[1])
BACKEND_PORT = int(sys.argv[2])
API_KEY = os.environ.get("COLAB_DS41_API_KEY", "")
VARIANT = os.environ.get("COLAB_DS41_VARIANT", "abiray-coder-uncensored-iq2xxs")
MODEL_ALIAS = os.environ.get("COLAB_DS41_MODEL_ALIAS", "DeepSeek-V4.1-Flash")
MODEL_REPO = os.environ.get("COLAB_DS41_MODEL_REPO", "")
MODEL_SPEC = os.environ.get("COLAB_DS41_MODEL_SPEC", "")
SERVER_LOG = Path("/tmp/ds41_server.log")
BOOTSTRAP_STATE_FILE = Path("/tmp/ds41_bootstrap_state.json")
SUPERVISOR_SPEC_FILE = Path("/tmp/ds41_supervisor.json")
COOKIE_NAME = "colab_ds41_auth"
SESSION_TOKEN = (
    hmac.new(API_KEY.encode("utf-8"), b"colab-ds41-session", hashlib.sha256).hexdigest()
    if API_KEY
    else ""
)
HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
}

PANEL_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepSeek-V4.1-Flash · Xolotl 原生监控台</title>
<style>
  :root, :root[data-theme="dark"] {
    --bg:#090d14; --card:#111824; --card2:#161f2e; --bd:#223047; --grid:#1e293b;
    --tx:#e6edf7; --mut:#8b9bb4; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --err:#f87171; --purp:#a78bfa;
    --log-tx:#cbd5e1; --bar-bg:#1e293b; --input-bg:#090d14;
    --active-bg:#172554; --active-bd:#1d4ed8;
    --badge-bg:#102a43; --badge-bd:#1e4976;
    --badge-ok-bg:#064e3b; --badge-ok-bd:#047857;
    --badge-purp-bg:#2e1065; --badge-purp-bd:#5b21b6;
    --shadow:0 2px 10px rgba(0,0,0,.32);
  }
  :root[data-theme="light"] {
    --bg:#f4f7fb; --card:#ffffff; --card2:#f8fafc; --bd:#dbe3ef; --grid:#e2e8f0;
    --tx:#0f172a; --mut:#64748b; --acc:#0284c7; --ok:#059669; --warn:#d97706; --err:#dc2626; --purp:#7c3aed;
    --log-tx:#334155; --bar-bg:#e2e8f0; --input-bg:#ffffff;
    --active-bg:#eff6ff; --active-bd:#93c5fd;
    --badge-bg:#e0f2fe; --badge-bd:#bae6fd;
    --badge-ok-bg:#d1fae5; --badge-ok-bd:#a7f3d0;
    --badge-purp-bg:#ede9fe; --badge-purp-bd:#ddd6fe;
    --shadow:0 1px 4px rgba(15,23,42,.06);
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; font-variant-numeric:tabular-nums; background:var(--bg); color:var(--tx); }
  .wrap { max-width:1460px; margin:0 auto; padding:16px 20px 28px; }
  .topbar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }
  .title-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--ok); box-shadow:0 0 8px var(--ok); display:inline-block; }
  h1 { font-size:19px; margin:0; font-weight:700; letter-spacing:-.01em; }
  .badge { font-size:11.5px; padding:3px 9px; border-radius:999px; background:var(--badge-bg); border:1px solid var(--badge-bd); color:var(--acc); font-weight:600; }
  .badge.ok { background:var(--badge-ok-bg); border-color:var(--badge-ok-bd); color:var(--ok); }
  .badge.purp { background:var(--badge-purp-bg); border-color:var(--badge-purp-bd); color:var(--purp); }
  .controls { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .btn, select, input[type=text] { background:var(--card2); color:var(--tx); border:1px solid var(--bd); padding:6px 11px; border-radius:8px; font-size:12.5px; cursor:pointer; }
  input[type=text] { cursor:text; background:var(--input-bg); }
  .btn:hover { border-color:var(--acc); }
  .btn-pri { background:#0284c7; border-color:#0284c7; color:#fff; font-weight:600; }
  .btn-pri:hover { background:#0369a1; }
  .btn-ok { background:#059669; border-color:#059669; color:#fff; font-weight:600; }
  .btn-warn { background:#d97706; border-color:#d97706; color:#fff; font-weight:600; }
  .btn-err { background:#dc2626; border-color:#dc2626; color:#fff; font-weight:600; }
  .btn:disabled { opacity:.55; cursor:not-allowed; }
  .engine-banner { border-radius:10px; padding:12px 15px; margin-bottom:12px; font-size:13px; display:flex; flex-direction:column; gap:9px; border:1px solid var(--active-bd); background:var(--active-bg); }
  .engine-banner.err-banner { border-color:var(--err); background:rgba(220,38,38,.12); }
  .engine-banner.warn-banner { border-color:var(--warn); background:rgba(217,119,6,.12); }
  .eb-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  .prog-track { height:8px; background:var(--bar-bg); border-radius:4px; overflow:hidden; width:100%; }
  .prog-fill { height:100%; background:linear-gradient(90deg,var(--acc),var(--ok)); transition:width .35s; }
  .prog-fill.err-fill { background:var(--err); }
  .prog-fill.warn-fill { background:var(--warn); }
  .stage-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:7px; }
  .stage-item { padding:7px 9px; border-radius:8px; border:1px solid var(--bd); background:var(--card2); font-size:11.5px; }
  .stage-item.st-done { border-color:var(--ok); }
  .stage-item.st-active { border-color:var(--acc); background:var(--badge-bg); }
  .stage-item.st-fail { border-color:var(--err); background:rgba(220,38,38,.12); }
  .stage-title { font-weight:600; display:flex; justify-content:space-between; gap:6px; }
  .stage-sub { color:var(--mut); margin-top:2px; font-size:11px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(275px,1fr)); gap:12px; margin-bottom:12px; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:12px; margin-bottom:12px; }
  .grid3 { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:12px; margin-bottom:12px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:13px 15px; box-shadow:var(--shadow); min-width:0; overflow:hidden; }
  .lbl { font-size:12px; color:var(--mut); margin-bottom:6px; display:flex; justify-content:space-between; align-items:center; gap:8px; }
  .val-row { display:flex; align-items:baseline; justify-content:space-between; gap:8px; }
  .val { font-size:21px; font-weight:700; line-height:1.2; }
  .val-pct { font-size:13px; font-weight:600; color:var(--mut); }
  .sub { font-size:12px; color:var(--mut); margin-top:6px; line-height:1.45; }
  .bar { height:7px; background:var(--bar-bg); border-radius:4px; overflow:hidden; margin-top:8px; }
  .bar > div { height:100%; background:linear-gradient(90deg,var(--acc),var(--ok)); transition:width .35s; }
  .kpi-wrap { background:var(--card); border:1px solid var(--bd); border-radius:12px; margin-bottom:12px; overflow:hidden; box-shadow:var(--shadow); }
  .kpi-table { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); }
  .kpi-cell { padding:11px 14px; border-right:1px solid var(--bd); border-bottom:1px solid var(--bd); }
  .kpi-cell .k { font-size:11.5px; color:var(--mut); margin-bottom:4px; }
  .kpi-cell .v { font-size:17px; font-weight:700; }
  .kpi-cell .d { font-size:11px; color:var(--mut); margin-top:2px; }
  .live-float { position:fixed; right:18px; bottom:18px; z-index:900; width:390px; max-width:calc(100vw - 28px); background:var(--card); border:1px solid var(--bd); border-radius:12px; box-shadow:0 10px 30px rgba(0,0,0,.22); overflow:hidden; transition:border-color .2s, box-shadow .2s; }
  .live-float.busy { border-color:var(--active-bd); box-shadow:0 10px 32px rgba(56,189,248,.18); }
  .live-float.collapsed { width:auto; min-width:230px; }
  .live-float.collapsed .lf-body { display:none; }
  .lf-head { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:9px 12px; background:var(--card2); border-bottom:1px solid var(--bd); cursor:pointer; user-select:none; font-size:12.5px; font-weight:600; }
  .live-float.collapsed .lf-head { border-bottom:none; }
  .lf-head-l { display:flex; align-items:center; gap:7px; min-width:0; }
  .lf-dot { width:8px; height:8px; border-radius:50%; background:var(--mut); flex-shrink:0; }
  .live-float.busy .lf-dot { background:var(--ok); box-shadow:0 0 0 3px rgba(34,197,94,.22); }
  .lf-head-r { display:flex; align-items:center; gap:6px; flex-shrink:0; }
  .lf-btn { background:transparent; border:1px solid var(--bd); color:var(--mut); border-radius:6px; padding:2px 7px; font-size:11px; cursor:pointer; }
  .lf-btn:hover { color:var(--tx); border-color:var(--acc); }
  .lf-body { padding:10px 12px; font-size:12px; }
  .lf-cur { padding:8px 10px; border-radius:8px; background:var(--active-bg); border:1px solid var(--active-bd); margin-bottom:8px; }
  .lf-cur.idle { background:var(--card2); border-color:var(--bd); color:var(--mut); }
  .lf-cur-top { display:flex; align-items:center; justify-content:space-between; gap:6px; font-weight:600; margin-bottom:5px; }
  .lf-pills { display:flex; flex-wrap:wrap; gap:5px; }
  .lf-preview { margin-top:6px; font-size:11px; color:var(--mut); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .lf-hist-hdr { font-size:11px; color:var(--mut); margin-bottom:5px; display:flex; justify-content:space-between; }
  .lf-hist { max-height:220px; overflow-y:auto; display:flex; flex-direction:column; gap:5px; }
  .lf-item { padding:6px 8px; border-radius:7px; background:var(--card2); border:1px solid var(--bd); font-size:11.5px; line-height:1.4; }
  .lf-item-top { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:2px; }
  .lf-item-meta { color:var(--mut); font-size:11px; display:flex; flex-wrap:wrap; gap:6px; }
  .pill-row { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .pill { font-size:11.5px; padding:3px 8px; border-radius:6px; background:var(--card2); border:1px solid var(--bd); color:var(--tx); }
  .tabs { display:flex; align-items:center; gap:6px; margin-bottom:10px; flex-wrap:wrap; }
  .tab { background:var(--card2); border:1px solid var(--bd); color:var(--mut); padding:5px 12px; border-radius:7px; font-size:12px; cursor:pointer; }
  .tab.on { background:var(--badge-bg); border-color:var(--badge-bd); color:var(--acc); font-weight:600; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--bd); }
  .scroll th, .scroll td { white-space:nowrap; }
  .grid3 table { table-layout:fixed; }
  .grid3 th, .grid3 td { white-space:normal; word-break:break-word; overflow-wrap:anywhere; vertical-align:top; }
  .grid3 th:first-child, .grid3 td:first-child { width:29%; }
  .grid3 th:nth-child(2), .grid3 td:nth-child(2) { width:31%; }
  th { color:var(--mut); font-weight:600; font-size:11.5px; background:var(--card); position:sticky; top:0; }
  .scroll { max-height:310px; overflow:auto; }
  pre { margin:0; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:11.5px; line-height:1.45; color:var(--log-tx); max-height:320px; overflow:auto; white-space:pre-wrap; word-break:break-all; }
  .login-box { max-width:420px; margin:12vh auto; background:var(--card); border:1px solid var(--bd); border-radius:14px; padding:26px; box-shadow:var(--shadow); }
  .login-box input[type=password] { width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--bd); background:var(--input-bg); color:var(--tx); font-size:14px; margin:12px 0; }
  .ok { color:var(--ok); } .warn { color:var(--warn); } .err { color:var(--err); } .acc { color:var(--acc); }
  .hide { display:none !important; }
  .tier-row { display:flex; align-items:center; gap:8px; margin:7px 0; font-size:12px; }
  .tier-lbl { width:98px; color:var(--mut); }
  .tier-track { flex:1; height:8px; background:var(--bar-bg); border-radius:4px; overflow:hidden; }
  .tier-fill { height:100%; border-radius:4px; }
  .tier-val { width:126px; text-align:right; font-weight:600; }
</style>
</head>
<body>
<div id="loginView" class="login-box hide">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
    <div style="font-size:18px;font-weight:700;">DeepSeek-V4.1-Flash 监控台</div>
    <select id="loginThemeSel" onchange="setThemeMode(this.value)">
      <option value="system">跟随系统</option>
      <option value="light">亮色</option>
      <option value="dark">暗色</option>
    </select>
  </div>
  <div class="sub">输入 API Key 查看 G4 实时 GPU、PCIe Gen5、15,360 MoE 专家驻留、Pass 拆解与原生请求记录。</div>
  <input id="tokInput" type="password" placeholder="sk-ds41-..." onkeydown="if(event.key==='Enter')doLogin()">
  <button class="btn btn-pri" style="width:100%;padding:10px;" onclick="doLogin()">进入监控台</button>
  <div id="loginErr" class="sub err" style="margin-top:8px;"></div>
</div>

<div id="appView" class="wrap hide">
  <div class="topbar">
    <div class="title-row">
      <span id="liveDot" class="dot"></span>
      <h1 id="mAlias">DeepSeek-V4.1-Flash</h1>
      <span id="mVariantBadge" class="badge">--</span>
      <span id="mEngine" class="badge">Xolotl</span>
      <span id="mSpecBadge" class="badge purp">1M NVFP4 KV · 103G RAM Engram</span>
      <span id="mStateBadge" class="badge ok">空闲就绪</span>
      <span id="mUptime" class="sub" style="margin:0;">引擎运行 --</span>
      <span id="streamStat" class="sub" style="margin:0;">SSE 连接中</span>
      <span id="mModelRepo" class="sub" style="margin:0;width:100%;">当前加载模型: --</span>
    </div>
    <div class="controls">
      <select id="themeSel" onchange="setThemeMode(this.value)">
        <option value="system">跟随系统</option>
        <option value="light">亮色</option>
        <option value="dark">暗色</option>
      </select>
      <select id="ivSel" onchange="setIntervalSec(this.value)">
        <option value="1000">1s 推送</option>
        <option value="1500" selected>1.5s 推送</option>
        <option value="3000">3s 推送</option>
        <option value="5000">5s 推送</option>
      </select>
      <select id="effortSel" title="测速思考深度">
        <option value="none">思考: 关闭</option>
        <option value="low">思考: 低 (50)</option>
        <option value="medium" selected>思考: 中 (62)</option>
        <option value="high">思考: 高 (75)</option>
        <option value="max">思考: 极限 (100)</option>
      </select>
      <button id="benchBtn" class="btn btn-pri" onclick="runQuickTest()">流式测速</button>
      <button id="btnStart" class="btn btn-ok" onclick="engineAction('start')">启动引擎</button>
      <button id="btnRestart" class="btn btn-warn" onclick="engineAction('restart')">重启引擎</button>
      <button id="btnStop" class="btn btn-err" onclick="engineAction('stop')">停止引擎</button>
      <button id="pauseBtn" class="btn" onclick="togglePause()">暂停</button>
      <button class="btn" onclick="doLogout()">退出</button>
    </div>
  </div>

  <div id="engineBanner" class="engine-banner hide"></div>

  <div class="grid4">
    <div class="card">
      <div class="lbl"><span>GPU 显存与 PCIe Gen5 总线</span><span id="gpuTemp" class="acc">--</span></div>
      <div class="val-row"><div id="gpuMem" class="val">--</div><span id="gpuPct" class="val-pct">--</span></div>
      <div class="bar"><div id="gpuBar" style="width:0%"></div></div>
      <div id="gpuSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>Decode 吞吐与 DSpark 投机解码</span><span id="peakTag" class="ok">--</span></div>
      <div class="val-row"><div id="lastSpeed" class="val ok">--</div><span id="decPct" class="val-pct">--</span></div>
      <div class="bar"><div id="decBar" style="width:0%"></div></div>
      <div id="lastSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>MoE 专家三级驻留 &amp; Engram</span><span id="cacheAvgTag" class="acc">--</span></div>
      <div class="val-row"><div id="ctxInfo" class="val">--</div><span id="kvPct" class="val-pct">--</span></div>
      <div class="bar"><div id="kvBar" style="width:0%"></div></div>
      <div id="ctxSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>宿主机 DDR5 / /dev/shm / NVMe IO</span><span id="cpuTag">--</span></div>
      <div class="val-row"><div id="ramInfo" class="val">--</div><span id="ramPct" class="val-pct">--</span></div>
      <div class="bar"><div id="ramBar" style="width:0%"></div></div>
      <div id="hostSub" class="sub">--</div>
    </div>
  </div>

  <div class="kpi-wrap">
    <div class="kpi-table">
      <div class="kpi-cell"><div class="k">累计完成请求</div><div id="sReqs" class="v">--</div><div id="dReqs" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">最近专家缓存命中</div><div id="sCacheHit" class="v acc">--</div><div id="dCacheHit" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">平均 / 峰值 Decode</div><div id="sAvgDec" class="v ok">--</div><div id="dAvgDec" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">首字延迟 (TTFT) 均值</div><div id="sAvgTtft" class="v acc">--</div><div id="dAvgTtft" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">DSpark 投机接受</div><div id="sAvgDf" class="v">--</div><div id="dAvgDf" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">会话 KV 缓存池</div><div id="sConvCache" class="v">--</div><div id="dConvCache" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">累计输入 Tokens</div><div id="sTotIn" class="v">--</div><div id="dTotIn" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">累计生成 Tokens</div><div id="sTotOut" class="v ok">--</div><div id="dTotOut" class="d">--</div></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="lbl"><span>Xolotl 实时 Decode 吞吐趋势 (tok/s · 60样本)</span><span id="tpPeak" class="ok">--</span></div>
      <svg id="tpChart" viewBox="0 0 640 140" style="width:100%;height:140px;display:block;"></svg>
    </div>
    <div class="card">
      <div class="lbl"><span>GPU 功耗 (W) &amp; PCIe RX 实时趋势 (60样本)</span><span id="pwrPeak" class="warn">--</span></div>
      <svg id="pwrChart" viewBox="0 0 640 140" style="width:100%;height:140px;display:block;"></svg>
    </div>
  </div>

  <div class="grid3">
    <div class="card">
      <div class="lbl"><span>MoE 专家驻留 &amp; 最近一次路由命中</span><span id="batchTot" class="acc">--</span></div>
      <div id="residencyBox" class="sub" style="margin-top:2px;">--</div>
      <div id="batchBox" class="sub" style="margin-top:8px;">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>Xolotl Pass 耗时拆解 (最近推理)</span><span id="specTag" class="acc">--</span></div>
      <table>
        <thead><tr><th>阶段</th><th>耗时</th><th>说明 / 占比</th></tr></thead>
        <tbody id="kernelBody"></tbody>
      </table>
    </div>
    <div class="card">
      <div class="lbl"><span>会话 KV 缓存池与引擎特性</span><span id="pipeHealth" class="ok">--</span></div>
      <table>
        <thead><tr><th>指标 / 组件</th><th>当前状态</th><th>详情</th></tr></thead>
        <tbody id="latBody"></tbody>
      </table>
      <div id="pipePills" class="pill-row"></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:12px;">
    <div class="lbl"><span>Xolotl 原生请求性能明细</span><span id="testRes" class="acc"></span></div>
    <div class="scroll">
      <table>
        <thead><tr><th>ID</th><th>时间</th><th>结束</th><th>Prompt (复用)</th><th>Output</th><th>首字</th><th>总耗时</th><th>Decode</th><th>专家命中率</th><th>File Blobs</th></tr></thead>
        <tbody id="reqBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="tabs">
      <button id="tabLog" class="tab on" onclick="switchTab('log')">实时引擎日志 (150行)</button>
      <button id="tabProm" class="tab" onclick="switchTab('metrics')">Xolotl 原生 /metrics 快照</button>
      <input id="logFilter" type="text" placeholder="关键词过滤 (如 serve / DSpark / arena / blocked)" oninput="renderBottom()" style="margin-left:auto;min-width:250px;">
    </div>
    <pre id="logBox"></pre>
  </div>

  <div id="liveFloat" class="live-float">
    <div class="lf-head" onclick="toggleLiveTips()">
      <div class="lf-head-l">
        <span class="lf-dot"></span>
        <span id="lfHeadTitle">实时 Tips · 空闲</span>
      </div>
      <div class="lf-head-r">
        <span id="lfCount" class="pill">0</span>
        <button class="lf-btn" onclick="clearLiveTips(event)">清空</button>
        <button id="lfToggleBtn" class="lf-btn">收起</button>
      </div>
    </div>
    <div class="lf-body">
      <div id="lfCur" class="lf-cur idle">等待新的推理任务...</div>
      <div class="lf-hist-hdr"><span>最近推理历史</span><span id="lfHistHint">自动记录</span></div>
      <div id="lfHist" class="lf-hist"><div class="sub" style="margin:0;">暂无推理历史</div></div>
    </div>
  </div>
</div>

<script>
let paused = false, es = null, intervalMs = 1500, activeTab = "log", lastData = null;
let tipHistory = [], liveSession = null;
const dismissedReqIds = new Set();
const $ = (id) => document.getElementById(id);

function escHtml(s) {
  const q = String.fromCharCode(34);
  return String(s ?? "").replace(/[&<>"]/g, (c) => (c === q ? "&quot;" : ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c] || c)));
}

function setTipsCollapsed(collapsed) {
  const el = $("liveFloat"), btn = $("lfToggleBtn");
  if (!el) return;
  el.classList.toggle("collapsed", !!collapsed);
  if (btn) btn.textContent = collapsed ? "展开" : "收起";
  try { localStorage.setItem("ds41_tips_collapsed", collapsed ? "1" : "0"); } catch (_) {}
}

function toggleLiveTips() {
  const el = $("liveFloat");
  if (!el) return;
  setTipsCollapsed(!el.classList.contains("collapsed"));
}

function clearLiveTips(ev) {
  if (ev) ev.stopPropagation();
  tipHistory = [];
  const reqs = lastData?.native?.requests || [];
  reqs.forEach((r) => { if (r && r.id) dismissedReqIds.add(String(r.id)); });
  renderLiveTips(lastData || {});
}

(function initTipsCollapse() {
  try {
    if (localStorage.getItem("ds41_tips_collapsed") === "1") setTipsCollapsed(true);
  } catch (_) {}
})();
const themeMedia = window.matchMedia("(prefers-color-scheme: dark)");

function applyTheme(mode) {
  const resolved = mode === "system" ? (themeMedia.matches ? "dark" : "light") : mode;
  document.documentElement.setAttribute("data-theme", resolved);
  if ($("themeSel")) $("themeSel").value = mode;
  if ($("loginThemeSel")) $("loginThemeSel").value = mode;
  if (lastData) {
    drawLineChart("tpChart", lastData.native?.history?.tok_s || [], "#38bdf8", 30);
    drawLineChart("pwrChart", lastData.native?.history?.gpu_power || [], "#fbbf24", 120);
  }
}

function setThemeMode(mode) {
  const val = (mode === "light" || mode === "dark") ? mode : "system";
  try { localStorage.setItem("colab_ds41_theme", val); } catch (_) {}
  applyTheme(val);
}

themeMedia.addEventListener("change", () => {
  let saved = "system";
  try { saved = localStorage.getItem("colab_ds41_theme") || "system"; } catch (_) {}
  if (saved === "system") applyTheme("system");
});

(function initTheme() {
  let saved = "system";
  try { saved = localStorage.getItem("colab_ds41_theme") || "system"; } catch (_) {}
  applyTheme(saved);
})();

function fmtUptime(sec) {
  if (sec == null) return "--";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = Math.floor(sec % 60);
  return (h ? h + "h " : "") + m + "m " + s + "s";
}

function fmtTime(ts) {
  if (!ts) return "--";
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 8);
}

function stopStream() {
  if (es) { es.close(); es = null; }
}

function startStream() {
  stopStream();
  if (paused) return;
  $("streamStat").textContent = "连接中...";
  es = new EventSource("/api/panel/stream?interval=" + (intervalMs / 1000).toFixed(1));
  es.onopen = () => {
    $("liveDot").style.background = "var(--ok)";
    $("streamStat").textContent = "SSE 实时流";
  };
  es.onmessage = (ev) => {
    if (paused) return;
    try { applySnapshot(JSON.parse(ev.data)); } catch (_) {}
  };
  es.onerror = () => {
    if (paused) return;
    $("liveDot").style.background = "var(--warn)";
    $("streamStat").textContent = "重连中...";
  };
}

function setIntervalSec(ms) {
  intervalMs = Number(ms) || 1500;
  if (!paused && $("appView") && !$("appView").classList.contains("hide")) startStream();
}

async function doLogin() {
  $("loginErr").textContent = "";
  const r = await fetch("/api/panel/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: $("tokInput").value.trim() })
  });
  if (!r.ok) { $("loginErr").textContent = "Token 不正确"; return; }
  $("tokInput").value = "";
  initApp();
}

async function doLogout() {
  stopStream();
  await fetch("/api/panel/logout", { method: "POST" });
  $("appView").classList.add("hide");
  $("loginView").classList.remove("hide");
}

function togglePause() {
  paused = !paused;
  $("pauseBtn").textContent = paused ? "恢复" : "暂停";
  $("liveDot").style.background = paused ? "var(--warn)" : "var(--ok)";
  if (paused) {
    stopStream();
    $("streamStat").textContent = "已暂停";
  } else {
    startStream();
  }
}

function switchTab(t) {
  activeTab = t;
  $("tabLog").classList.toggle("on", t === "log");
  $("tabProm").classList.toggle("on", t === "metrics");
  renderBottom();
}

function renderBottom() {
  if (!lastData) return;
  const q = ($("logFilter").value || "").trim().toLowerCase();
  const src = activeTab === "log"
    ? (lastData.logs || [])
    : JSON.stringify(lastData.native_summary || {}, null, 2).split("\\n");
  const filtered = q ? src.filter(l => l.toLowerCase().includes(q)) : src;
  const box = $("logBox");
  box.textContent = filtered.join("\\n");
  if (activeTab === "log" && !q) box.scrollTop = box.scrollHeight;
}

function drawLineChart(svgId, arr, color, maxFloor) {
  const svg = $(svgId);
  if (!arr || arr.length === 0) { svg.innerHTML = ""; return 0; }
  const cs = getComputedStyle(document.documentElement);
  const gridCol = (cs.getPropertyValue("--grid") || "#1e293b").trim();
  const mutCol = (cs.getPropertyValue("--mut") || "#64748b").trim();
  const vals = arr.map(v => Number(v || 0));
  const maxV = Math.max(maxFloor, ...vals);
  const w = 640, h = 140, padL = 42, padR = 10, padT = 10, padB = 18;
  const grid = [0, 0.5, 1].map(f => {
    const y = padT + (1 - f) * (h - padT - padB);
    const v = Math.round(maxV * f);
    return '<line x1="' + padL + '" y1="' + y + '" x2="' + (w - padR) + '" y2="' + y + '" stroke="' + gridCol + '" stroke-width="1"/>' +
           '<text x="4" y="' + (y + 4) + '" fill="' + mutCol + '" font-size="10">' + v + '</text>';
  }).join("");
  const pts = vals.map((v, i) => {
    const x = padL + (i / Math.max(1, vals.length - 1)) * (w - padL - padR);
    const y = padT + (1 - v / maxV) * (h - padT - padB);
    return x.toFixed(1) + "," + y.toFixed(1);
  }).join(" ");
  svg.innerHTML = grid + '<polyline fill="none" stroke="' + color + '" stroke-width="2.2" points="' + pts + '"/>';
  return Math.max(...vals);
}

async function runQuickTest() {
  const btn = $("benchBtn");
  btn.disabled = true; btn.textContent = "流式测速中...";
  $("testRes").textContent = "正在流式请求 (stream=true)...";
  const t0 = performance.now();
  let ttft = null, chunks = 0, usageTok = 0;
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: $("mAlias").textContent,
        messages: [{ role: "user", content: "输出 1 到 20 的平方数，尽量简洁。" }],
        reasoning_effort: $("effortSel")?.value || "medium",
        max_tokens: 256,
        stream: true
      })
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\\n");
      buf = lines.pop() || "";
      for (const ln of lines) {
        if (!ln.startsWith("data:")) continue;
        const p = ln.slice(5).trim();
        if (!p || p === "[DONE]") continue;
        try {
          const obj = JSON.parse(p);
          if (ttft === null && obj.choices?.[0]?.delta) {
            ttft = ((performance.now() - t0) / 1000).toFixed(1);
            $("testRes").textContent = "首字 " + ttft + "s，接收流中...";
          }
          if (obj.choices?.[0]?.delta?.content || obj.choices?.[0]?.delta?.reasoning_content) chunks += 1;
          if (obj.usage?.completion_tokens) usageTok = obj.usage.completion_tokens;
        } catch (_) {}
      }
    }
    const dt = (performance.now() - t0) / 1000;
    const tok = usageTok || chunks;
    const genDt = ttft ? Math.max(0.1, dt - Number(ttft)) : dt;
    $("testRes").textContent = "实测完成: " + tok + " tok | TTFT " + (ttft || dt.toFixed(1)) + "s | 生成 " + (tok / genDt).toFixed(1) + " tok/s";
    await refresh();
  } catch (e) {
    $("testRes").textContent = "测速失败: " + e.message;
  } finally {
    btn.disabled = false; btn.textContent = "流式测速";
  }
}

async function engineAction(act) {
  const labels = { start: "启动引擎", restart: "重启引擎", stop: "停止引擎" };
  const btn = act === "start" ? $("btnStart") : (act === "restart" ? $("btnRestart") : $("btnStop"));
  if (btn) btn.disabled = true;
  $("testRes").textContent = "正在执行: " + (labels[act] || act) + "...";
  try {
    const r = await fetch("/api/panel/engine/" + act, { method: "POST" });
    const d = await r.json();
    $("testRes").textContent = d.ok ? ("指令已发送: " + (labels[act] || act) + " (" + (d.state || "--") + ")") : ("操作失败: " + (d.error || r.status));
    await refresh();
  } catch (e) {
    $("testRes").textContent = "请求失败: " + e.message;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function refresh() {
  if (paused) return;
  const r = await fetch("/api/panel/snapshot", { cache: "no-store" });
  if (r.status === 401) {
    stopStream();
    $("appView").classList.add("hide");
    $("loginView").classList.remove("hide");
    return;
  }
  applySnapshot(await r.json());
}

function renderLiveTips(d) {
  const box = $("liveFloat"), headTitle = $("lfHeadTitle"), cntEl = $("lfCount"), curEl = $("lfCur"), histEl = $("lfHist");
  if (!box || !curEl || !histEl) return;
  const nat = d?.native || {};
  const live = nat.live || {};
  const sup = d?.supervisor || {};
  const isRunning = (sup.state || (Object.keys(nat).length ? "running" : "preparing")) === "running";
  const isBusy = isRunning && live.state && live.state !== "idle" && live.state !== "unloaded";

  const reqs = Array.isArray(nat.requests) ? nat.requests : [];
  for (let i = reqs.length - 1; i >= 0; i -= 1) {
    const r = reqs[i];
    if (!r || !r.id || dismissedReqIds.has(String(r.id))) continue;
    const id = String(r.id);
    const item = {
      id,
      time: fmtTime(r.time),
      finish: r.finish || "stop",
      prompt: Number(r.prompt_tokens || 0),
      reused: Number(r.reused || 0),
      output: Number(r.output_tokens || 0),
      tps: Number(r.decode_tok_s || 0),
      dur: Number(r.duration_s || 0),
      ttft: r.first_engine_token_s != null ? Number(r.first_engine_token_s) : null,
    };
    const idx = tipHistory.findIndex((h) => h.id === id);
    if (idx >= 0) tipHistory[idx] = item;
    else tipHistory.unshift(item);
  }
  if (tipHistory.length > 30) tipHistory.length = 30;

  box.classList.toggle("busy", !!isBusy);
  if (cntEl) cntEl.textContent = String(tipHistory.length);

  if (isBusy) {
    const pr = Number(live.prompt_read || 0), pt = Number(live.prompt_total || live.prompt_tokens || 0);
    const gen = Number(live.generated || 0), mx = Number(live.max_tokens || 0);
    const isReading = live.state === "reading";
    const taskPct = isReading ? (pt > 0 ? Math.min(100, Math.round((pr / pt) * 100)) : 0) : (mx > 0 ? Math.min(100, Math.round((gen / mx) * 100)) : 0);
    const tps = Number(live.tok_s || 0).toFixed(1);
    const elap = Number(live.elapsed_s || 0).toFixed(1);
    const phaseTxt = escHtml(live.phase || live.state || "generating");
    liveSession = { pt, gen, tps, elap };
    if (headTitle) headTitle.textContent = "生成中 · " + tps + " tok/s · " + gen + " tok";
    curEl.className = "lf-cur";
    const snippet = String(live.output || live.thinking || "").trim().replace(/\\s+/g, " ");
    curEl.innerHTML =
      '<div class="lf-cur-top"><span>' + phaseTxt + ' (' + taskPct + '%)</span><span class="ok">' + tps + ' tok/s</span></div>' +
      '<div class="lf-pills">' +
        '<span class="pill">Prompt ' + (isReading ? (pr + "/" + pt) : pt) + '</span>' +
        '<span class="pill">输出 ' + gen + (mx > 0 ? ("/" + mx) : "") + '</span>' +
        '<span class="pill">' + elap + 's</span>' +
      '</div>' +
      '<div class="prog-track" style="margin-top:6px;"><div class="prog-fill" style="width:' + taskPct + '%"></div></div>' +
      (snippet ? ('<div class="lf-preview">' + escHtml(snippet.slice(-90)) + '</div>') : "");
  } else {
    liveSession = null;
    const latest = tipHistory[0];
    if (headTitle) {
      headTitle.textContent = latest ? ("空闲 · 最近 " + latest.tps.toFixed(1) + " tok/s") : "实时 Tips · 空闲";
    }
    curEl.className = "lf-cur idle";
    curEl.textContent = latest
      ? ("上一条已完成: " + latest.output + " tok · " + latest.tps.toFixed(1) + " tok/s · " + latest.dur.toFixed(1) + "s")
      : "当前空闲，等待新的推理任务...";
  }

  if (!tipHistory.length) {
    histEl.innerHTML = '<div class="sub" style="margin:0;">暂无推理历史</div>';
  } else {
    histEl.innerHTML = tipHistory.map((h) => {
      const fCls = h.finish === "error" ? "err" : (h.finish === "length" ? "warn" : "ok");
      const reuseTxt = h.reused > 0 ? (" (复用 " + h.reused + ")") : "";
      const ttftTxt = h.ttft != null ? (" · 首字 " + h.ttft.toFixed(2) + "s") : "";
      return '<div class="lf-item">' +
        '<div class="lf-item-top"><span><strong>' + escHtml(h.id.slice(0, 8)) + '</strong> · ' + escHtml(h.time) + '</span><span class="' + fCls + '">' + escHtml(h.finish) + ' · ' + h.tps.toFixed(1) + ' tok/s</span></div>' +
        '<div class="lf-item-meta"><span>P:' + h.prompt + reuseTxt + '</span><span>O:' + h.output + '</span><span>' + h.dur.toFixed(1) + 's' + ttftTxt + '</span></div>' +
      '</div>';
    }).join("");
  }
}

function applySnapshot(d) {
  lastData = d;
  const x = d.xolotl || {};
  const nat = d.native || {};
  const eng = nat.engine || {};
  const live = nat.live || {};
  const tot = nat.totals || {};
  const hw = nat.hardware || {};
  const cc = nat.conversation_cache || {};
  const reqs = nat.requests || [];
  const hist = nat.history || {};
  const sup = d.supervisor || {};
  const boot = d.bootstrap || {};

  const supState = sup.state || (Object.keys(nat).length ? "running" : "preparing");
  const isRunning = supState === "running";
  const isBusy = isRunning && live.state && live.state !== "idle";

  $("mAlias").textContent = d.model_alias || eng.model || "DeepSeek-V4.1-Flash";
  $("mEngine").textContent = "Xolotl · " + (eng.mode || "fast routing");
  const specMeta = sup.meta || {};
  const loadedRepo = specMeta.repo || d.model_repo || d.variant || "--";
  const loadedSpec = specMeta.model_spec || d.model_spec || "";
  if ($("mVariantBadge")) $("mVariantBadge").textContent = specMeta.variant || d.variant || "--";
  if ($("mModelRepo")) $("mModelRepo").textContent = "当前加载模型: " + loadedRepo + (loadedSpec ? (" · " + loadedSpec) : "");
  const fastTag = (x.shadow_info && x.shadow_info !== "--") ? ("v4-fast (" + x.shadow_info + ")") : (specMeta.fast_mode ? "v4-fast" : "原精全显存");
  const pbVal = specMeta.prompt_batch || 16384;
  const pbTag = "PB " + (pbVal >= 1024 ? Math.round(pbVal / 1024) + "K" : pbVal);

  const badgeMap = {
    preparing: ["准备环境中", "badge"],
    loading: ["引擎加载中", "badge"],
    restarting: ["引擎重启中", "badge"],
    crashed: ["引擎已崩溃", "badge err"],
    stopped: ["引擎已停止", "badge warn"],
    running: [isBusy ? ("推理中 (" + (live.phase || live.state) + ")") : "空闲就绪", "badge ok"],
  };
  const [bTxt, bCls] = badgeMap[supState] || ["未知状态", "badge"];
  $("mStateBadge").textContent = bTxt;
  $("mStateBadge").className = bCls;
  $("liveDot").style.background = supState === "crashed" ? "var(--err)" : (isRunning ? "var(--ok)" : "var(--warn)");
  $("mUptime").textContent = "引擎运行 " + fmtUptime(d.engine_uptime_sec ?? sup.uptime_s);

  if ($("btnStart")) $("btnStart").disabled = (supState === "running" || supState === "loading" || supState === "restarting" || supState === "preparing");
  if ($("btnRestart")) $("btnRestart").disabled = (supState === "preparing");
  if ($("btnStop")) $("btnStop").disabled = (supState === "stopped" || supState === "preparing");
  if ($("benchBtn")) $("benchBtn").disabled = !isRunning;

  const banner = $("engineBanner");
  if (!isRunning) {
    banner.classList.remove("hide", "err-banner", "warn-banner");
    const prog = sup.progress || {};
    const pct = prog.progress_pct ?? 0;
    const verdict = prog.verdict || supState;
    if (supState === "crashed" || verdict === "failed") banner.classList.add("err-banner");
    else if (supState === "stopped" || verdict === "stalled_warning") banner.classList.add("warn-banner");
    const elapsedTxt = sup.uptime_s != null ? (" · 已耗时 " + fmtUptime(sup.uptime_s)) : "";
    const pidTxt = sup.pid ? (" · PID " + sup.pid) : "";
    const detailTxt = supState === "preparing"
      ? (boot.detail || "正在准备模型与引擎文件...")
      : supState === "crashed"
        ? ("退出码 " + (sup.last_exit_code ?? "--") + " · " + (sup.last_error || "请查看下方实时日志"))
        : (sup.loading_detail || boot.detail || "等待引擎就绪...");
    const titleMap = { preparing: "正在部署/下载依赖", loading: "引擎加载中", restarting: "引擎重启中", crashed: "引擎加载/运行失败 (Web 控制面仍在线)", stopped: "引擎已手动停止" };
    const fillCls = (supState === "crashed" || verdict === "failed") ? "prog-fill err-fill" : (verdict === "stalled_warning" || supState === "stopped" ? "prog-fill warn-fill" : "prog-fill");
    const stagesHtml = (prog.stages || []).map(st => {
      const icon = st.status === "done" ? "✅" : (st.status === "active" ? "⏳" : (st.status === "failed" ? "❌" : "○"));
      const cls = st.status === "done" ? "st-done" : (st.status === "active" ? "st-active" : (st.status === "failed" ? "st-fail" : "st-pending"));
      return '<div class="stage-item ' + cls + '"><div class="stage-title"><span>' + icon + ' ' + st.label + '</span><span>' + (st.pct != null ? st.pct + '%' : '') + '</span></div><div class="stage-sub">' + (st.detail || '--') + '</div></div>';
    }).join("");
    const actBtn = (supState === "crashed" || supState === "stopped")
      ? '<button class="btn btn-ok" onclick="engineAction(&quot;start&quot;)">立即拉起引擎</button>'
      : (verdict === "stalled_warning" ? '<button class="btn btn-warn" onclick="engineAction(&quot;restart&quot;)">卡顿重启引擎</button>' : '<span class="pill">控制面在线 · 实时监控中</span>');
    const ior = d.io_rates || {};
    const ioLiveTxt = " · 盘读 " + (ior.disk_read_mb_s || 0).toFixed(1) + " MB/s · 显存增量 " + ((ior.vram_rate_mb_s || 0) >= 0 ? "+" : "") + (ior.vram_rate_mb_s || 0).toFixed(1) + " MB/s" + (ior.log_age_s != null ? (" · 日志 " + ior.log_age_s + "s 前") : "");
    banner.innerHTML =
      '<div class="eb-head"><div><strong>' + (titleMap[supState] || supState) + ' · ' + (prog.verdict_text || '') + ' (' + pct + '%)' + pidTxt + elapsedTxt + '</strong><div class="sub" style="margin-top:3px;">' + detailTxt + ioLiveTxt + '</div></div>' + actBtn + '</div>' +
      '<div class="prog-track"><div class="' + fillCls + '" style="width:' + pct + '%"></div></div>' +
      (stagesHtml ? '<div class="stage-grid">' + stagesHtml + '</div>' : '');
  } else {
    banner.classList.add("hide");
  }

  renderLiveTips(d);

  if (d.gpu) {
    const pct = ((d.gpu.mem_used_mib / d.gpu.mem_total_mib) * 100).toFixed(1);
    $("gpuMem").textContent = (d.gpu.mem_used_mib / 1024).toFixed(1) + " / " + (d.gpu.mem_total_mib / 1024).toFixed(1) + " GiB";
    $("gpuPct").textContent = pct + "%";
    $("gpuBar").style.width = pct + "%";
    $("gpuTemp").textContent = d.gpu.temp_c + "°C · " + d.gpu.power_w + "/" + d.gpu.power_limit_w + "W";
    const pcie = hw.gpu_pcie_gen ? ("PCIe Gen" + hw.gpu_pcie_gen + " x" + hw.gpu_pcie_width + " RX " + (hw.gpu_pcie_rx_mb || 0).toFixed(1) + " / TX " + (hw.gpu_pcie_tx_mb || 0).toFixed(1) + " MB/s") : ("SM " + d.gpu.clock_mhz + "MHz");
    $("gpuSub").textContent = d.gpu.name + " · GPU " + d.gpu.util_gpu + "% · MemBW " + d.gpu.util_mem + "% · " + pcie;
  }

  const reqDecs = reqs.map(r => Number(r.decode_tok_s || 0)).filter(v => v > 0);
  const lastTps = Number(live.tok_s || x.last_decode_tps || (reqDecs[0] || 0));
  const peakTps = Math.max(lastTps, ...(reqDecs.length ? reqDecs : [0]), ...(x.dec_samples?.length ? x.dec_samples : [0]));
  $("peakTag").textContent = "峰值 " + peakTps.toFixed(1) + " tok/s";
  $("lastSpeed").textContent = lastTps > 0 ? lastTps.toFixed(2) + " tok/s" : "--";
  const decPct = Math.min(100, (lastTps / 50) * 100).toFixed(0);
  $("decPct").textContent = lastTps > 0 ? decPct + "% (50基准)" : "--";
  $("decBar").style.width = decPct + "%";
  $("lastSub").textContent = "DSpark: " + (x.dspark_passes || 0) + " passes · " + (x.dspark_tok_pass ?? "--") + " tok/pass (均 " + (x.dspark_all_avg ?? "--") + ") · Lookup " + (x.lookup_info || "--");

  const vramExp = eng.experts_vram || x.vram_experts || 0;
  const arenaExp = eng.arena_experts || 0;
  const totalExp = Number(specMeta.total_experts || 15360);
  const fileExp = Math.max(0, totalExp - vramExp - arenaExp);
  const residentPct = (((vramExp + arenaExp) / totalExp) * 100).toFixed(1);
  const ctxVal = Number(eng.ctx || specMeta.ctx_size || 1048576);
  const ctxLabel = ctxVal >= 1048576 ? (ctxVal / 1048576).toFixed(0) + "M Ctx" : (ctxVal / 1024).toFixed(0) + "K Ctx";
  $("mSpecBadge").textContent = ctxLabel + " " + (x.kv_mode || "NVFP4 KV") + " · " + fastTag + " · " + pbTag + " · " + (x.engram_info || "103G RAM Engram");
  $("cacheAvgTag").textContent = ctxLabel;
  $("ctxInfo").textContent = vramExp + " VRAM + " + arenaExp + " RAM";
  $("kvPct").textContent = residentPct + "% 内存驻留";
  $("kvBar").style.width = residentPct + "%";
  $("ctxSub").textContent = "NVMe 冷专家: " + fileExp + " · Engram: " + (x.engram_info || "103G IQ4_NL (/dev/shm)");

  if (d.host) {
    const rp = ((d.host.used_gib / d.host.total_gib) * 100).toFixed(1);
    $("ramInfo").textContent = d.host.used_gib + " / " + d.host.total_gib + " GiB";
    $("ramPct").textContent = rp + "%";
    $("ramBar").style.width = rp + "%";
    $("cpuTag").textContent = "CPU " + (hw.cpu ?? d.host.cpu_pct) + "% · " + d.host.cores + "核";
    const dr = (hw.disk_read_mb != null && hw.disk_read_mb > 0) ? hw.disk_read_mb : (d.io_rates?.disk_read_mb_s || 0);
    const dw = (hw.disk_write_mb != null && hw.disk_write_mb > 0) ? hw.disk_write_mb : (d.io_rates?.disk_write_mb_s || 0);
    const ioTxt = "NVMe 读 " + dr.toFixed(1) + " / 写 " + dw.toFixed(1) + " MB/s";
    $("hostSub").textContent = "/dev/shm " + d.host.shm_used_gib + "/" + d.host.shm_total_gib + " GiB · " + ioTxt + " · 盘剩 " + d.host.disk_free_gib + " GiB";
  }

  const avgDec = reqDecs.length ? (reqDecs.reduce((a, b) => a + b, 0) / reqDecs.length) : 0;
  const ttftList = reqs.map(r => Number(r.first_engine_token_s || 0)).filter(v => v > 0);
  const avgTtft = ttftList.length ? (ttftList.reduce((a, b) => a + b, 0) / ttftList.length) : null;
  const hitList = reqs.map(r => Number(r.hit_rate || 0)).filter(v => v > 0);
  const avgHit = hitList.length ? ((hitList.reduce((a, b) => a + b, 0) / hitList.length) * 100).toFixed(1) : (x.expert_hit_pct || 0);

  $("sReqs").textContent = tot.requests ?? reqs.length;
  $("dReqs").textContent = "队列 " + (live.queued || 0) + " · 复用 " + (tot.reused || 0) + " tok";
  $("sCacheHit").textContent = avgHit + "%";
  $("dCacheHit").textContent = "最近推理 VRAM " + (x.exp_hit || 0) + " / " + (x.exp_total || 0);
  $("sAvgDec").textContent = avgDec ? avgDec.toFixed(1) + " tok/s" : "--";
  $("dAvgDec").textContent = "峰值 " + peakTps.toFixed(1) + " tok/s";
  $("sAvgTtft").textContent = avgTtft != null ? avgTtft.toFixed(1) + " s" : "--";
  $("dAvgTtft").textContent = "最近 Prefill " + (x.last_prefill_tps ?? "--") + " tok/s";
  $("sAvgDf").textContent = x.dspark_tok_pass ? x.dspark_tok_pass + " tok/pass" : "--";
  $("dAvgDf").textContent = "全局均 " + (x.dspark_all_avg ?? "--") + " · Lookup " + (x.lookup_info || "--");
  $("sConvCache").textContent = (cc.budget_mib || 8192) + " MiB";
  $("dConvCache").textContent = (cc.slots || 64) + " 槽 · 已复用 " + (cc.requests_reused || 0) + " 次";
  $("sTotIn").textContent = tot.prompt_tokens ?? 0;
  $("dTotIn").textContent = "Prefill " + ((tot.prompt_ms || 0) / 1000).toFixed(1) + " s";
  $("sTotOut").textContent = tot.output_tokens ?? 0;
  $("dTotOut").textContent = "Decode " + ((tot.decode_ms || 0) / 1000).toFixed(1) + " s";

  const tpArr = hist.tok_s || [];
  const maxTp = drawLineChart("tpChart", tpArr, "#38bdf8", 30);
  $("tpPeak").textContent = "图峰 " + maxTp.toFixed(1) + " · 历史峰 " + peakTps.toFixed(1) + " tok/s";
  const pwrArr = hist.gpu_power || [];
  const maxPwr = drawLineChart("pwrChart", pwrArr, "#fbbf24", 120);
  $("pwrPeak").textContent = "功耗峰 " + maxPwr.toFixed(0) + " W · PCIe RX " + (hw.gpu_pcie_rx_mb || 0).toFixed(1) + " MB/s";

  $("batchTot").textContent = "总路由 " + (x.exp_total || 0) + " 次";
  const resTiers = [
    ["VRAM 常驻", vramExp, "#34d399"],
    ["DDR5 Arena", arenaExp, "#38bdf8"],
    ["NVMe 冷专家", fileExp, "#fbbf24"],
  ];
  $("residencyBox").innerHTML = resTiers.map(([name, cnt, col]) => {
    const p = ((cnt / totalExp) * 100).toFixed(1);
    return '<div class="tier-row"><div class="tier-lbl">' + name + '</div><div class="tier-track"><div class="tier-fill" style="width:' + p + '%;background:' + col + ';"></div></div><div class="tier-val">' + cnt + ' (' + p + '%)</div></div>';
  }).join("");

  const expTot = Math.max(1, x.exp_total || 1);
  const routeTiers = [
    ["最近 VRAM Hit", x.exp_hit || 0, "#34d399"],
    ["最近 PCIe RAM", x.exp_pcie || 0, "#38bdf8"],
    ["最近 File NVMe", x.exp_file || 0, "#fbbf24"],
  ];
  $("batchBox").innerHTML = routeTiers.map(([name, cnt, col]) => {
    const p = ((cnt / expTot) * 100).toFixed(1);
    return '<div class="tier-row"><div class="tier-lbl">' + name + '</div><div class="tier-track"><div class="tier-fill" style="width:' + p + '%;background:' + col + ';"></div></div><div class="tier-val">' + cnt + ' (' + p + '%)</div></div>';
  }).join("");

  const ps = x.pass_split || {};
  $("specTag").textContent = ps.total_ms ? ps.total_ms + " ms/pass" : "--";
  $("kernelBody").innerHTML = [
    ["Verify 总耗时", (ps.total_ms ?? "--") + " ms", "单次 DSpark 验证"],
    ["Dense / MoE Tier", (ps.dense_ms ?? "--") + " / " + (ps.tier_ms ?? "--") + " ms", "稠密层 / 专家计算"],
    ["Draft + Sample", (ps.draft_ms ?? "--") + " / " + (ps.sample_ms ?? "--") + " ms", "草稿 + 采样"],
    ["File 磁盘阻塞", (ps.file_blocked_ms ?? "--") + " ms", (ps.file_blocked_pct ?? "--") + "% 占比"],
    ["Arena 动态重排", (x.rebalance_planned ?? "--") + " swaps", "已发布 " + (x.rebalance_published ?? 0)],
  ].map(r => "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td><td class='sub'>" + r[2] + "</td></tr>").join("");

  $("pipeHealth").textContent = (d.status?.loaded ? "已加载" : "就绪") + " · 并发 " + (d.status?.concurrency?.serving ?? 1);
  $("latBody").innerHTML = [
    ["当前加载模型", specMeta.variant || d.variant || "--", loadedRepo],
    ["会话 KV 缓存", (cc.enabled ? "已开启" : "关闭") + " (" + (cc.slots || 64) + "槽)", "已用 " + ((cc.bytes || 0) / (1024*1024)).toFixed(0) + " / " + (cc.budget_mib || 8192) + " MiB"],
    ["前缀 / 会话复用", (cc.requests_reused || 0) + " 次", "累计复用 " + (cc.reused_tokens || 0) + " tok"],
    ["Park / Restore", (cc.parks || 0) + " / " + (cc.restores || 0), "驱逐 " + (cc.evictions || 0)],
    ["Engram N-gram", "103.0 GiB", "IQ4_NL (/dev/shm 内存盘)"],
    ["协议方言", "3 种", "/chat/completions · /messages · /responses"],
  ].map(r => "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td><td class='sub'>" + r[2] + "</td></tr>").join("");

  $("pipePills").innerHTML = [
    "路由: " + (eng.mode || "0.5 / 0.3"),
    "KV: " + (x.kv_mode || "NVFP4"),
    "Shadow: " + fastTag,
    "Prefill: " + pbTag,
    "结构化输出: JSON Schema",
  ].map(t => '<span class="pill">' + t + '</span>').join("");

  $("reqBody").innerHTML = reqs.map(r =>
    "<tr><td><code>" + (r.id || "--") + "</code></td><td>" + fmtTime(r.time) + "</td><td>" + (r.finish || "--") + "</td><td>" + (r.prompt_tokens ?? "--") + " (" + (r.reused ?? 0) + ")</td><td>" + (r.output_tokens ?? "--") + "</td><td>" + (r.first_engine_token_s != null ? r.first_engine_token_s.toFixed(1) + "s" : "--") + "</td><td>" + (r.duration_s != null ? r.duration_s.toFixed(1) + "s" : "--") + "</td><td class='ok'>" + (r.decode_tok_s != null ? r.decode_tok_s.toFixed(1) + " tok/s" : "--") + "</td><td class='acc'>" + (r.hit_rate != null ? (r.hit_rate * 100).toFixed(1) + "%" : "--") + "</td><td>" + (r.file_blobs ?? "--") + "</td></tr>"
  ).join("");

  renderBottom();
}

async function initApp() {
  $("loginView").classList.add("hide");
  $("appView").classList.remove("hide");
  await refresh();
  startStream();
}

(async () => {
  const r = await fetch("/api/panel/snapshot", { cache: "no-store" });
  if (r.status === 401) $("loginView").classList.remove("hide");
  else initApp();
})();
</script>
</body>
</html>
"""


def fetch_backend_json(path):
    try:
        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=2.0)
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        if resp.status == 200:
            return json.loads(raw.decode("utf-8"))
    except Exception:
        pass
    return None


def read_gpu_info():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.current.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip().splitlines()
        if out:
            p = [x.strip() for x in out[0].split(",")]
            if len(p) >= 9:
                return {
                    "name": p[0],
                    "util_gpu": float(p[1]),
                    "util_mem": float(p[2]),
                    "mem_used_mib": float(p[3]),
                    "mem_total_mib": float(p[4]),
                    "power_w": round(float(p[5]), 1),
                    "power_limit_w": round(float(p[6]), 0),
                    "temp_c": float(p[7]),
                    "clock_mhz": int(float(p[8])),
                }
    except Exception:
        pass
    return None


def read_host_info():
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, _, rest = line.partition(":")
            val = rest.strip().split(" ")[0]
            if val.isdigit():
                info[k] = int(val) * 1024
        tot = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        gb = 1024 ** 3
        du = shutil.disk_usage("/content" if Path("/content").exists() else "/")
        shm_u = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None
        load_1m = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
        cores = os.cpu_count() or 1
        return {
            "total_gib": round(tot / gb, 1),
            "used_gib": round(max(0, tot - avail) / gb, 1),
            "avail_gib": round(avail / gb, 1),
            "shm_used_gib": round(shm_u.used / gb, 1) if shm_u else 0.0,
            "shm_total_gib": round(shm_u.total / gb, 1) if shm_u else 0.0,
            "disk_free_gib": round(du.free / gb, 1),
            "disk_total_gib": round(du.total / gb, 1),
            "cores": cores,
            "load_1m": round(load_1m, 2),
            "cpu_pct": round(min(100.0, (load_1m / cores) * 100.0), 1),
        }
    except Exception:
        return None


def parse_xolotl_log(lines):
    out = {
        "kv_mode": "NVFP4 + MXFP4",
        "vram_experts": 7181,
        "engram_info": "103G IQ4_NL (/dev/shm)",
        "shadow_info": "--",
        "last_decode_tps": 0.0,
        "last_prefill_tps": None,
        "dspark_passes": 0,
        "dspark_tok_pass": None,
        "dspark_all_avg": None,
        "lookup_info": "--",
        "exp_hit": 0,
        "exp_pcie": 0,
        "exp_file": 0,
        "exp_total": 0,
        "expert_hit_pct": 0.0,
        "rebalance_planned": None,
        "rebalance_published": 0,
        "pass_split": {},
        "dec_samples": [],
    }
    for ln in lines:
        if "kv: compressed KV" in ln:
            out["kv_mode"] = ln.split("kv:", 1)[1].strip().split("(")[0].strip()
        m_sh = re.search(r"shadow:\s+(\d+)\s+experts", ln)
        if m_sh:
            out["shadow_info"] = m_sh.group(1) + " experts"
        elif "shadow: NOT used" in ln:
            out["shadow_info"] = "未生效"
        m_v = re.search(r"(\d+)\s+experts stay", ln)
        if m_v:
            out["vram_experts"] = int(m_v.group(1))
        m_lk = re.search(r"serve:\s+lookup\s+(\d+/\d+)\s+drafts", ln)
        if m_lk:
            out["lookup_info"] = m_lk.group(1)
        m_reb = re.search(r"arena rebalance:\s+(\d+)\s+swaps planned\s+\(so far\s+\d+\s+retired,\s+(\d+)\s+published", ln)
        if m_reb:
            out["rebalance_planned"] = int(m_reb.group(1))
            out["rebalance_published"] = int(m_reb.group(2))
        m_pr = re.search(r"serve:\s+prompt\s+\d+\s+tokens.*=\s+([\d.]+)\s+tok/s", ln)
        if m_pr:
            out["last_prefill_tps"] = float(m_pr.group(1))
        m_dec = re.search(r"serve:\s+\d+\s+tokens in [\d.]+ s =\s+([\d.]+)\s+tok/s.*experts:\s+(\d+)\s+hit,\s+(\d+)\s+cpu,\s+(\d+)\s+pcie,\s+(\d+)\s+file", ln)
        if m_dec:
            tps = float(m_dec.group(1))
            out["last_decode_tps"] = tps
            out["dec_samples"].append(tps)
            h, p, f = int(m_dec.group(2)), int(m_dec.group(4)), int(m_dec.group(5))
            tot = max(1, h + p + f)
            out["exp_hit"], out["exp_pcie"], out["exp_file"] = h, p, f
            out["exp_total"] = tot
            out["expert_hit_pct"] = round((h / tot) * 100.0, 1)
        m_ds = re.search(r"serve:\s+DSpark\s+(\d+)\s+passes,\s+([\d.]+)\s+tokens/pass\s+\(all requests\s+([\d.]+)\)", ln)
        if m_ds:
            out["dspark_passes"] = int(m_ds.group(1))
            out["dspark_tok_pass"] = float(m_ds.group(2))
            out["dspark_all_avg"] = float(m_ds.group(3))
        m_ps = re.search(
            r"pass split\s+([\d.]+)\s+ms/pass\s+=\s+verify\s+[\d.]+\s+\(dense\s+([\d.]+),\s+tier\s+([\d.]+).*?\)\s+\+\s+sample\s+([\d.]+)\s+\+\s+draft\s+([\d.]+).*?file blocked\s+([\d.]+)\s+ms/pass\s+\(([\d.]+)%",
            ln,
        )
        if m_ps:
            out["pass_split"] = {
                "total_ms": float(m_ps.group(1)),
                "dense_ms": float(m_ps.group(2)),
                "tier_ms": float(m_ps.group(3)),
                "sample_ms": float(m_ps.group(4)),
                "draft_ms": float(m_ps.group(5)),
                "file_blocked_ms": float(m_ps.group(6)),
                "file_blocked_pct": float(m_ps.group(7)),
            }
    return out


def read_bootstrap_state():
    if BOOTSTRAP_STATE_FILE.exists():
        try:
            return json.loads(BOOTSTRAP_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"phase": "preparing", "detail": "正在初始化控制面..."}


class EngineSupervisor:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.log_f = None
        self.state = "preparing"
        self.started_at = None
        self.ready_at = None
        self.crashed_at = None
        self.last_exit_code = None
        self.last_error = ""
        self.loading_detail = ""
        self.meta = {}
        self.health_path = "/v1/models"
        self.kill_patterns = ["ds41_generate", "serve_ds41.py"]
        self._fail_streak = 0
        self._adopt_existing_locked()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _adopt_existing_locked(self):
        if SUPERVISOR_SPEC_FILE.exists():
            try:
                spec = json.loads(SUPERVISOR_SPEC_FILE.read_text(encoding="utf-8"))
                self.meta = spec.get("meta") or {}
                self.health_path = spec.get("health_path") or "/v1/models"
                self.kill_patterns = spec.get("kill_patterns") or ["ds41_generate", "serve_ds41.py"]
            except Exception:
                pass
        if self._probe_health(self.health_path):
            self.state = "running"
            self.ready_at = time.time()
            self.loading_detail = ""

    def _kill_patterns_locked(self):
        for pat in self.kill_patterns:
            try:
                subprocess.run(["pkill", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass

    def _stop_proc_locked(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            deadline = time.time() + 5.0
            while time.time() < deadline and self.proc.poll() is None:
                time.sleep(0.2)
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        self._kill_patterns_locked()
        if self.log_f is not None:
            try:
                self.log_f.close()
            except Exception:
                pass
            self.log_f = None
        self.proc = None

    def start(self):
        with self.lock:
            if not SUPERVISOR_SPEC_FILE.exists():
                return {"ok": False, "error": "引擎尚未准备就绪，请等待模型下载完成"}
            if self.proc is not None and self.proc.poll() is None and self.state in ("loading", "running", "restarting"):
                return {"ok": True, "state": self.state, "detail": "引擎已在运行或加载中"}
            spec = json.loads(SUPERVISOR_SPEC_FILE.read_text(encoding="utf-8"))
            self.meta = spec.get("meta") or {}
            self.health_path = spec.get("health_path") or "/v1/models"
            self.kill_patterns = spec.get("kill_patterns") or ["ds41_generate", "serve_ds41.py"]
            self._kill_patterns_locked()
            time.sleep(0.5)

            log_path = Path(spec.get("log_path") or str(SERVER_LOG))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_f = open(log_path, "w", encoding="utf-8")

            env = os.environ.copy()
            for k, v in (spec.get("env_overrides") or {}).items():
                env[str(k)] = str(v)

            self.proc = subprocess.Popen(
                spec["cmd"],
                stdin=subprocess.DEVNULL,
                stdout=self.log_f,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                start_new_session=True,
            )
            self.state = "loading"
            self.started_at = time.time()
            self.ready_at = None
            self.crashed_at = None
            self.last_exit_code = None
            self.last_error = ""
            self.loading_detail = "正在拉起推理引擎进程..."
            return {"ok": True, "state": self.state, "pid": self.proc.pid}

    def stop(self):
        with self.lock:
            self.state = "stopped"
            self._stop_proc_locked()
            self.loading_detail = "引擎已手动停止"
            return {"ok": True, "state": self.state}

    def restart(self):
        with self.lock:
            self.state = "restarting"
            self._stop_proc_locked()
            self.loading_detail = "正在清理旧进程并重启..."
        return self.start()

    def _probe_health(self, health_path):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=1.5)
            conn.request("GET", health_path)
            resp = conn.getresponse()
            resp.read()
            conn.close()
            return resp.status == 200
        except Exception:
            return False

    def _extract_loading_detail(self):
        if not SERVER_LOG.exists():
            return ""
        try:
            tail = SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            for ln in reversed(tail):
                s = ln.strip()
                if any(k in s for k in ("serve: ready", "VRAM ready seed", "DSpark:", "loaded in", "tier:", "arena:", "still starting", "shadow:")):
                    return s[-160:]
            return tail[-1][-160:] if tail else ""
        except Exception:
            return ""

    def _poll_loop(self):
        while True:
            time.sleep(1.5)
            with self.lock:
                if self.proc is None:
                    if self.state == "running":
                        hp = self.health_path
                    else:
                        if SUPERVISOR_SPEC_FILE.exists() and self.state == "preparing":
                            self.loading_detail = "准备完成，等待拉起引擎..."
                        continue
                else:
                    rc = self.proc.poll()
                    if rc is not None:
                        if self.state not in ("stopped", "restarting"):
                            self.state = "crashed"
                            self.crashed_at = time.time()
                            self.last_exit_code = rc
                            self.last_error = self._extract_loading_detail() or f"Process exited with code {rc}"
                        continue
                    cur_state = self.state
                    hp = self.health_path
            healthy = self._probe_health(hp)
            if self.proc is None:
                with self.lock:
                    if self.proc is None and self.state == "running":
                        if healthy:
                            self._fail_streak = 0
                        else:
                            self._fail_streak += 1
                            if self._fail_streak >= 3:
                                self.state = "crashed"
                                self.crashed_at = time.time()
                                self.last_error = self._extract_loading_detail() or "Adopted engine became unreachable"
                continue
            detail = self._extract_loading_detail() if cur_state in ("loading", "restarting") else ""
            with self.lock:
                if self.proc is not None and self.proc.poll() is None:
                    if healthy and self.state in ("loading", "restarting"):
                        self.state = "running"
                        self.ready_at = time.time()
                        self.loading_detail = ""
                    elif detail:
                        self.loading_detail = detail

    def build_progress(self, log_lines, gpu, host, boot, io_rates=None):
        st_snap = self.status_dict()
        state = st_snap["state"]
        io_r = io_rates or {}
        dr = float(io_r.get("disk_read_mb_s") or 0.0)
        vr = float(io_r.get("vram_rate_mb_s") or 0.0)
        log_age = io_r.get("log_age_s")
        rate_str = f" · 盘读 {dr:.0f} MB/s" + (f" · 显存 {vr:+.0f} MB/s" if abs(vr) >= 1 else "") + (f" · 日志 {log_age}s 前" if log_age is not None else "")
        text = "\n".join(log_lines or [])
        spec_ready = SUPERVISOR_SPEC_FILE.exists()
        has_init = any(k in text for k in ("shadow:", "kv:", "ds41_dense:", "ds41: stage"))
        has_arena_start = "arena:" in text or "ds41: stage" in text
        has_arena_done = "arena: pinned" in text or "tier:" in text
        has_loaded = "loaded in " in text
        has_dspark = "DSpark:" in text
        has_vram_done = "VRAM ready seed" in text or "serve: ready" in text
        has_conv_pool = "serve: conversation pool" in text

        vram_mib = float((gpu or {}).get("mem_used_mib") or 0.0)
        ram_used = float((host or {}).get("used_gib") or 0.0)

        stages = []
        # 1. prep
        if spec_ready:
            stages.append({"id": "prep", "label": "1. 环境与模型", "status": "done", "pct": 100, "detail": "权重/Engram 已就绪"})
        else:
            stages.append({"id": "prep", "label": "1. 环境与模型", "status": "active", "pct": 50, "detail": (boot or {}).get("detail") or "准备文件中"})
        # 2. init
        if has_arena_start or has_loaded or state == "running":
            stages.append({"id": "init", "label": "2. 引擎与 v4-fast", "status": "done", "pct": 100, "detail": "Shadow 与内核已映射"})
        elif has_init:
            stages.append({"id": "init", "label": "2. 引擎与 v4-fast", "status": "active", "pct": 60, "detail": "正在映射权重与路由"})
        else:
            stages.append({"id": "init", "label": "2. 引擎与 v4-fast", "status": "pending", "pct": 0, "detail": "等待启动"})
        # 3. arena
        if (self.meta or {}).get("arena_gib") == 0:
            stages.append({"id": "arena", "label": "3. DDR5 Arena", "status": "done", "pct": 100, "detail": "跳过 (全显存 0 Arena 模式)"})
        elif has_arena_done or has_loaded or state == "running":
            stages.append({"id": "arena", "label": "3. DDR5 Arena", "status": "done", "pct": 100, "detail": "52 GiB 内存池已锁定"})
        elif has_arena_start:
            apct = int(min(95, max(10, ((ram_used - 105.0) / 52.0) * 100))) if ram_used > 105 else 20
            stages.append({"id": "arena", "label": "3. DDR5 Arena", "status": "active", "pct": apct, "detail": f"填充中 ({ram_used:.1f} GiB)"})
        else:
            stages.append({"id": "arena", "label": "3. DDR5 Arena", "status": "pending", "pct": 0, "detail": "等待初始化"})
        # 4. dspark
        if has_dspark or has_vram_done or state == "running":
            stages.append({"id": "dspark", "label": "4. DSpark 投机模型", "status": "done", "pct": 100, "detail": "2.91 GB 已上卡"})
        elif has_loaded:
            stages.append({"id": "dspark", "label": "4. DSpark 投机模型", "status": "active", "pct": 60, "detail": f"载入 sidecar{rate_str}"})
        else:
            stages.append({"id": "dspark", "label": "4. DSpark 投机模型", "status": "pending", "pct": 0, "detail": "等待主干加载"})
        # 5. vram
        if has_vram_done or state == "running":
            stages.append({"id": "vram", "label": "5. VRAM 专家回填", "status": "done", "pct": 100, "detail": f"{vram_mib/1024:.1f} GiB 专家已就位"})
        elif has_dspark:
            vpct = int(min(95, max(15, (vram_mib / 96200.0) * 100))) if vram_mib > 0 else 20
            vdet = f"显存已满 ({vram_mib/1024:.1f} GiB)，收尾中{rate_str}" if vram_mib >= 94000 else f"填充显存 ({vram_mib/1024:.1f} GiB){rate_str}"
            stages.append({"id": "vram", "label": "5. VRAM 专家回填", "status": "active", "pct": vpct, "detail": vdet})
        else:
            stages.append({"id": "vram", "label": "5. VRAM 专家回填", "status": "pending", "pct": 0, "detail": "等待 DSpark 完成"})
        # 6. ready
        if state == "running":
            stages.append({"id": "ready", "label": "6. 会话池与 API", "status": "done", "pct": 100, "detail": "/v1/models 200 就绪"})
        elif has_conv_pool or has_vram_done:
            stages.append({"id": "ready", "label": "6. 会话池与 API", "status": "active", "pct": 80, "detail": "正在开放 HTTP API"})
        else:
            stages.append({"id": "ready", "label": "6. 会话池与 API", "status": "pending", "pct": 0, "detail": "等待 VRAM 就绪"})

        weights = [10, 15, 35, 10, 25, 5]
        if state == "running":
            for s in stages:
                s["status"] = "done"
                s["pct"] = 100
            return {"progress_pct": 100, "verdict": "ready", "verdict_text": "加载成功 · API 已就绪", "stages": stages}

        if state == "crashed":
            marked = False
            for s in stages:
                if not marked and s["status"] != "done":
                    s["status"] = "failed"
                    s["detail"] = st_snap.get("last_error") or "进程异常退出"
                    marked = True
            pct = int(sum(w * (s["pct"] / 100.0) for w, s in zip(weights, stages)))
            return {"progress_pct": pct, "verdict": "failed", "verdict_text": f"加载失败 (退出码 {st_snap.get('last_exit_code')})", "stages": stages}

        if state == "stopped":
            pct = int(sum(w * (s["pct"] / 100.0) for w, s in zip(weights, stages)))
            return {"progress_pct": pct, "verdict": "stopped", "verdict_text": "引擎已手动停止", "stages": stages}

        pct = int(min(99, sum(w * (s["pct"] / 100.0) for w, s in zip(weights, stages))))
        log_stale_s = 0
        if SERVER_LOG.exists():
            try:
                log_stale_s = time.time() - SERVER_LOG.stat().st_mtime
            except Exception:
                log_stale_s = 0
        if state in ("loading", "restarting") and log_stale_s > 180:
            return {"progress_pct": pct, "verdict": "stalled_warning", "verdict_text": f"疑似卡顿 (日志 {int(log_stale_s)}s 无更新)", "stages": stages}
        return {"progress_pct": pct, "verdict": "loading", "verdict_text": "正在加载中", "stages": stages}

    def status_dict(self):
        with self.lock:
            now = time.time()
            uptime_s = None
            if self.state == "running" and self.ready_at:
                uptime_s = int(max(0, now - self.ready_at))
            elif self.state in ("loading", "restarting") and self.started_at:
                uptime_s = int(max(0, now - self.started_at))
            return {
                "state": self.state,
                "pid": self.proc.pid if (self.proc and self.proc.poll() is None) else None,
                "uptime_s": uptime_s,
                "started_at": self.started_at,
                "ready_at": self.ready_at,
                "crashed_at": self.crashed_at,
                "last_exit_code": self.last_exit_code,
                "last_error": self.last_error,
                "loading_detail": self.loading_detail,
                "meta": self.meta,
            }


SUPERVISOR = EngineSupervisor()
_IO_STATE = {"ts": 0.0, "r_sec": 0, "w_sec": 0, "vram_mib": None, "r_mb_s": 0.0, "w_mb_s": 0.0, "vram_mb_s": 0.0}
_IO_LOCK = threading.Lock()


def read_sys_io_rates(gpu):
    now = time.time()
    r_sec, w_sec = 0, 0
    try:
        for ln in Path("/proc/diskstats").read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) >= 14 and not p[2].startswith(("loop", "ram", "dm-")):
                if re.match(r"^(nvme\d+n\d+|sd[a-z]+|vd[a-z]+)$", p[2]):
                    r_sec += int(p[5])
                    w_sec += int(p[9])
    except Exception:
        pass
    cur_vram = float(gpu.get("mem_used_mib")) if (gpu and gpu.get("mem_used_mib") is not None) else None
    with _IO_LOCK:
        dt = now - _IO_STATE["ts"]
        if _IO_STATE["ts"] > 0 and dt >= 0.4:
            _IO_STATE["r_mb_s"] = round(max(0, r_sec - _IO_STATE["r_sec"]) * 512 / (1024 * 1024 * dt), 1)
            _IO_STATE["w_mb_s"] = round(max(0, w_sec - _IO_STATE["w_sec"]) * 512 / (1024 * 1024 * dt), 1)
            if cur_vram is not None and _IO_STATE["vram_mib"] is not None:
                _IO_STATE["vram_mb_s"] = round((cur_vram - _IO_STATE["vram_mib"]) * 1.048576 / dt, 1)
        if _IO_STATE["ts"] == 0.0 or dt >= 0.4:
            _IO_STATE["ts"] = now
            _IO_STATE["r_sec"] = r_sec
            _IO_STATE["w_sec"] = w_sec
            _IO_STATE["vram_mib"] = cur_vram
        r_mb, w_mb, v_mb = _IO_STATE["r_mb_s"], _IO_STATE["w_mb_s"], _IO_STATE["vram_mb_s"]
    log_age = None
    if SERVER_LOG.exists():
        try:
            log_age = int(max(0, now - SERVER_LOG.stat().st_mtime))
        except Exception:
            pass
    return {"disk_read_mb_s": r_mb, "disk_write_mb_s": w_mb, "vram_rate_mb_s": v_mb, "log_age_s": log_age}


def collect_snapshot():
    lines = []
    if SERVER_LOG.exists():
        try:
            lines = SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-800:]
        except Exception:
            lines = []
    gpu = read_gpu_info()
    host = read_host_info()
    io_rates = read_sys_io_rates(gpu)
    xolotl = parse_xolotl_log(lines)
    sup = SUPERVISOR.status_dict()
    boot = read_bootstrap_state()
    sup["progress"] = SUPERVISOR.build_progress(lines, gpu, host, boot, io_rates=io_rates)
    native = fetch_backend_json("/metrics") or {} if sup["state"] == "running" else {}
    status = fetch_backend_json("/v1/status") or {} if sup["state"] == "running" else {}
    since_ts = (native.get("totals") or {}).get("since")
    engine_uptime = int(max(0, time.time() - since_ts)) if since_ts else sup.get("uptime_s")

    native_summary = {
        "engine": native.get("engine"),
        "live": native.get("live"),
        "totals": native.get("totals"),
        "conversation_cache": native.get("conversation_cache"),
        "hardware": native.get("hardware"),
        "requests_count": len(native.get("requests") or []),
    }

    return {
        "ok": True,
        "variant": VARIANT,
        "model_alias": MODEL_ALIAS,
        "model_repo": (sup.get("meta") or {}).get("repo") or MODEL_REPO or VARIANT,
        "model_spec": (sup.get("meta") or {}).get("model_spec") or MODEL_SPEC,
        "engine_uptime_sec": engine_uptime,
        "supervisor": sup,
        "bootstrap": boot,
        "io_rates": io_rates,
        "gpu": gpu,
        "host": host,
        "xolotl": xolotl,
        "native": native,
        "status": status,
        "native_summary": native_summary,
        "logs": lines[-150:],
    }


def rewrite_response_json(path_only, raw_bytes):
    if not raw_bytes:
        return raw_bytes
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return raw_bytes
    if not isinstance(data, dict):
        return raw_bytes
    changed = False
    if path_only == "/v1/models":
        for lk in ("data", "models"):
            if isinstance(data.get(lk), list):
                for item in data[lk]:
                    if isinstance(item, dict):
                        if MODEL_ALIAS and "id" in item and item["id"] != MODEL_ALIAS:
                            item["id"] = MODEL_ALIAS
                            changed = True
                        ctx_len = int(item.get("max_model_len") or (item.get("meta") or {}).get("n_ctx") or 1048576)
                        max_out = min(131072, ctx_len)
                        for fk, fv in (
                            ("context_length", ctx_len),
                            ("max_model_len", ctx_len),
                            ("max_output_tokens", max_out),
                            ("max_completion_tokens", max_out),
                            ("reasoning", True),
                            ("supports_reasoning", True),
                            ("reasoning_supported_efforts", ["none", "minimal", "low", "medium", "high", "xhigh", "max"]),
                            ("reasoning_effort_range", [0, 100]),
                        ):
                            if item.get(fk) != fv:
                                item[fk] = fv
                                changed = True
    return json.dumps(data, ensure_ascii=False).encode("utf-8") if changed else raw_bytes


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _is_authorized(self):
        if not API_KEY:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), API_KEY):
            return True
        xkey = self.headers.get("X-API-Key", "")
        if xkey and hmac.compare_digest(xkey.strip(), API_KEY):
            return True
        for part in (self.headers.get("Cookie", "") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == COOKIE_NAME and SESSION_TOKEN and hmac.compare_digest(v, SESSION_TOKEN):
                return True
        return False

    def _send_json(self, code, obj, extra_headers=None):
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if extra_headers:
            for hk, hv in extra_headers:
                self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def _handle(self):
        parsed = urlsplit(self.path)
        path_only = parsed.path
        if path_only == "/__proxy_health":
            self._send_json(200, {"ok": True})
            return
        if path_only == "/api/panel/health":
            sup = SUPERVISOR.status_dict()
            boot = read_bootstrap_state()
            self._send_json(200, {
                "ok": True,
                "panel": "online",
                "engine_state": sup["state"],
                "uptime_s": sup.get("uptime_s"),
                "phase": boot.get("phase"),
                "detail": sup.get("loading_detail") or boot.get("detail") or "",
            })
            return
        if path_only == "/metrics":
            self._send_json(403, {"error": "Metrics endpoint disabled"})
            return
        if self.command == "GET" and path_only == "/":
            payload = PANEL_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            return
        if self.command == "POST" and path_only == "/api/panel/login":
            ln = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            tok = str(body.get("token", "")).strip()
            if API_KEY and not hmac.compare_digest(tok, API_KEY):
                self._send_json(401, {"ok": False})
                return
            self._send_json(200, {"ok": True}, [("Set-Cookie", f"{COOKIE_NAME}={SESSION_TOKEN}; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800")])
            return
        if self.command == "POST" and path_only == "/api/panel/logout":
            self._send_json(200, {"ok": True}, [("Set-Cookie", f"{COOKIE_NAME}=; Path=/; HttpOnly; Max-Age=0")])
            return
        if self.command == "GET" and path_only == "/api/panel/snapshot":
            if not self._is_authorized():
                self._send_json(401, {"ok": False})
                return
            self._send_json(200, collect_snapshot())
            return
        if self.command == "GET" and path_only == "/api/panel/stream":
            if not self._is_authorized():
                self._send_json(401, {"ok": False})
                return
            qs = parse_qs(parsed.query)
            try:
                iv = min(10.0, max(1.0, float((qs.get("interval") or ["1.5"])[0])))
            except Exception:
                iv = 1.5
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    payload = ("data: " + json.dumps(collect_snapshot(), ensure_ascii=False) + "\n\n").encode("utf-8")
                    self.wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
                    self.wfile.flush()
                    time.sleep(iv)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        if self.command == "POST" and path_only == "/api/panel/engine/start":
            if not self._is_authorized():
                self._send_json(401, {"ok": False})
                return
            res = SUPERVISOR.start()
            self._send_json(200 if res.get("ok") else 409, res)
            return
        if self.command == "POST" and path_only == "/api/panel/engine/restart":
            if not self._is_authorized():
                self._send_json(401, {"ok": False})
                return
            res = SUPERVISOR.restart()
            self._send_json(200 if res.get("ok") else 409, res)
            return
        if self.command == "POST" and path_only == "/api/panel/engine/stop":
            if not self._is_authorized():
                self._send_json(401, {"ok": False})
                return
            res = SUPERVISOR.stop()
            self._send_json(200, res)
            return
        if (path_only.startswith("/v1/") or path_only == "/props") and not self._is_authorized():
            self._send_json(401, {"error": {"code": 401, "message": "Invalid API Key"}})
            return

        sup = SUPERVISOR.status_dict()
        if sup["state"] != "running":
            self._send_json(503, {
                "error": {
                    "code": 503,
                    "type": "engine_unavailable",
                    "state": sup["state"],
                    "detail": sup.get("loading_detail") or read_bootstrap_state().get("detail") or "",
                    "message": f"Engine is {sup['state']}, please check Web Panel for progress.",
                }
            })
            return

        ln = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(ln) if ln > 0 else b""
        fwd = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS and k.lower() != "content-length"}
        if body or self.command in ("POST", "PUT", "PATCH"):
            fwd["Content-Length"] = str(len(body))

        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=3600)
        try:
            conn.request(self.command, self.path, body=body if body else None, headers=fwd)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            ctype = (resp.getheader("Content-Type") or "").lower()
            is_stream = "text/event-stream" in ctype or resp.getheader("Content-Length") is None
            for k, v in resp.getheaders():
                if k.lower() not in HOP_HEADERS and k.lower() != "content-length":
                    self.send_header(k, v)
            if is_stream:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    if conn.sock is not None:
                        conn.sock.settimeout(15.0)
                except Exception:
                    pass
                stream_t0 = time.time()
                while True:
                    try:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    except (socket.timeout, TimeoutError):
                        if time.time() - stream_t0 > 3600:
                            break
                        ka = b": keepalive\n\n"
                        self.wfile.write(f"{len(ka):x}\r\n".encode("ascii") + ka + b"\r\n")
                        self.wfile.flush()
                        continue
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                data = resp.read()
                if path_only.startswith("/v1/") and "application/json" in ctype:
                    data = rewrite_response_json(path_only, data)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)
                    self.wfile.flush()
        except (ConnectionRefusedError, http.client.HTTPException, OSError) as exc:
            try:
                self._send_json(502, {"error": {"code": 502, "type": "backend_error", "message": str(exc)}})
            except Exception:
                pass
        finally:
            conn.close()

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def do_OPTIONS(self):
        self._handle()


if __name__ == "__main__":
    srv = ReusableThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), ProxyHandler)
    srv.serve_forever()

'''


def start_proxy(
    port: int,
    backend_port: int,
    api_key: str,
    variant: str,
    model_alias: str,
    model_repo: str = "",
    model_spec: str = "",
) -> subprocess.Popen[str]:
    PROXY_SCRIPT.write_text(PROXY_SOURCE, encoding="utf-8")
    PROXY_SCRIPT.chmod(0o755)
    log_f = open(PROXY_LOG, "w", encoding="utf-8")
    env = os.environ.copy()
    env["COLAB_DS41_API_KEY"] = api_key
    env["COLAB_DS41_VARIANT"] = variant
    env["COLAB_DS41_MODEL_ALIAS"] = model_alias
    env["COLAB_DS41_MODEL_REPO"] = model_repo
    env["COLAB_DS41_MODEL_SPEC"] = model_spec
    proc = subprocess.Popen(
        [sys.executable, "-u", str(PROXY_SCRIPT), str(port), str(backend_port)],
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/__proxy_health", timeout=2) as r:
                if r.status == 200:
                    log(f"Auth proxy listening on 127.0.0.1:{port} -> 127.0.0.1:{backend_port}")
                    return proc
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Proxy failed to become ready")


def start_tunnel(cfg: dict[str, Any]) -> str:
    tunnel = str(cfg.get("tunnel", "cloudflare")).lower()
    port = int(cfg.get("port", 8000))
    if tunnel == "none":
        return f"http://127.0.0.1:{port}"
    if tunnel == "cloudflare":
        if not CLOUDFLARED_BIN.exists():
            download_file("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", CLOUDFLARED_BIN)
            CLOUDFLARED_BIN.chmod(0o755)
        cf_token = str(cfg.get("cloudflared_token", "")).strip()
        cf_public = str(cfg.get("cloudflared_public_url", "")).strip().rstrip("/")
        log_f = open(TUNNEL_LOG, "w", encoding="utf-8")
        if cf_token:
            subprocess.Popen([str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "run", "--token", cf_token], stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            time.sleep(4)
            if not cf_public:
                raise RuntimeError("cloudflared_token provided, but cloudflared_public_url is empty")
            return cf_public
        subprocess.Popen([str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"], stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        deadline = time.time() + 45
        while time.time() < deadline:
            if TUNNEL_LOG.exists():
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", TUNNEL_LOG.read_text(errors="replace"))
                if m:
                    return m.group(0)
            time.sleep(1)
        raise TimeoutError("Timed out waiting for trycloudflare.com URL")
    raise ValueError(f"Unsupported tunnel mode: {tunnel}")


def load_config() -> dict[str, Any]:
    cfg_path = os.environ.get("COLAB_LLM_CFG_PATH") or (sys.argv[1] if len(sys.argv) > 1 else "")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    if not str(cfg.get("api_key", "")).strip():
        cfg["api_key"] = "sk-ds41-" + secrets.token_urlsafe(18)
    return cfg


def trigger_supervisor_start(port: int, api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/panel/engine/start",
        data=b"{}",
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sync_cache_to_drive(cfg: dict[str, Any]) -> tuple[Path, list[str]]:
    drive_cache = get_drive_cache_dir(cfg)
    if drive_cache is None:
        raise RuntimeError("Google Drive 未挂载 (/content/drive/MyDrive 不存在)。")

    variant = str(cfg.get("variant", "abiray-coder-uncensored-iq2xxs")).strip() or "abiray-coder-uncensored-iq2xxs"
    copied = []

    exe = XOLOTL_ROOT / "build-xolotl" / "ds41_generate"
    if exe.exists() and exe.is_file():
        dst_exe = drive_cache / "bin" / "ds41_generate"
        if fast_copy_file(exe, dst_exe, "ds41_generate"):
            copied.append(str(dst_exe))

    shm_engram = Path("/dev/shm/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf")
    if shm_engram.exists() and shm_engram.stat().st_size > 100 * 1024 ** 3:
        dst_eng = drive_cache / "engram" / shm_engram.name
        if fast_copy_file(shm_engram, dst_eng, "103 GiB Engram"):
            copied.append(str(dst_eng))

    model_dir = MODEL_ROOT / variant
    if model_dir.exists():
        dst_model_dir = drive_cache / variant
        for p in sorted(model_dir.iterdir()):
            if p.is_symlink() or not p.is_file():
                continue
            if fast_copy_file(p, dst_model_dir / p.name, p.name):
                copied.append(str(dst_model_dir / p.name))
        tok_dir = model_dir / "tokenizer"
        if tok_dir.exists():
            for tf in sorted(tok_dir.iterdir()):
                if tf.is_file():
                    fast_copy_file(tf, dst_model_dir / "tokenizer" / tf.name, f"tokenizer/{tf.name}")

    return drive_cache, copied


def backup_to_drive(cfg: dict[str, Any]) -> int:
    if not is_drive_mounted():
        err = "Google Drive 未挂载 (/content/drive/MyDrive 不存在)。请先在 Colab 网页或 colab drivemount 完成挂载后重试。"
        print(f"{RESULT_PREFIX}{json.dumps({'ok': False, 'error': err}, ensure_ascii=False)}", flush=True)
        return 1

    variant = str(cfg.get("variant", "abiray-coder-uncensored-iq2xxs")).strip() or "abiray-coder-uncensored-iq2xxs"
    drive_cache, copied = sync_cache_to_drive(cfg)
    res = {
        "ok": True,
        "backup_to_drive": True,
        "drive_cache_dir": str(drive_cache),
        "variant": variant,
        "files_synced": len(copied),
    }
    print(f"{RESULT_PREFIX}{json.dumps(res, ensure_ascii=False)}", flush=True)
    return 0


def main() -> int:
    cfg = load_config()
    if bool(cfg.get("backup_to_drive", False)):
        return backup_to_drive(cfg)

    kill_existing_processes()
    SUPERVISOR_SPEC_FILE.unlink(missing_ok=True)
    write_bootstrap_state("starting_panel", "正在启动独立 Web 控制面与 Cloudflare 隧道...")
    gpu_info, cuda_ver = detect_gpu_and_cuda()
    log(f"GPU: {gpu_info} | CUDA: {cuda_ver}")

    variant = str(cfg.get("variant", "abiray-coder-uncensored-iq2xxs")).strip() or "abiray-coder-uncensored-iq2xxs"
    model_alias = str(cfg.get("model_alias", "DeepSeek-V4.1-Flash")).strip() or "DeepSeek-V4.1-Flash"
    spec_def = VARIANTS.get(variant, {})
    model_repo = str(spec_def.get("display_model") or spec_def.get("repo") or cfg.get("custom_repo") or variant)
    model_spec = str(spec_def.get("model_spec") or "")
    port = int(cfg.get("port", 8000))
    backend_port = port + 1

    start_proxy(port, backend_port, cfg["api_key"], variant, model_alias, model_repo, model_spec)
    public_url = start_tunnel(cfg)
    log(f"Control Plane & Web Panel LIVE: {public_url}")

    if variant in ("xolotl-xq-v4-uncensored", "abiray-coder-uncensored-iq2xxs"):
        write_bootstrap_state("building_xolotl", "正在校验/编译 Xolotl ds41_generate (sm_120)...")
        install_xolotl(cfg)
        write_bootstrap_state("preparing_engram", "正在准备 /dev/shm 103 GiB IQ4_NL Engram...")
        engram_dir = ensure_engram_dir(cfg)
        if variant == "abiray-coder-uncensored-iq2xxs":
            write_bootstrap_state("downloading_model", "正在校验/下载 Abiray Uncensored Coder (67.2 GiB 全显存版)...")
            model_dir, first_shard = download_xolotl_coder_uncensored(cfg, engram_dir)
            if bool(cfg.get("prepare_only", False)):
                res = {
                    "ok": True,
                    "prepared": True,
                    "variant": variant,
                    "model_alias": model_alias,
                    "model_dir": str(model_dir),
                    "public_url": public_url,
                    "gpu_info": gpu_info,
                }
                print(f"{RESULT_PREFIX}{json.dumps(res, ensure_ascii=False)}", flush=True)
                return 0
            build_xolotl_supervisor_spec(cfg, model_dir, engram_dir, backend_port, variant=variant, model_path=first_shard)
        else:
            write_bootstrap_state("downloading_model", "正在校验/下载 V4 模型与 Tokenizer...")
            model_dir = download_xolotl_v4(cfg)
            if bool(cfg.get("prepare_only", False)):
                res = {
                    "ok": True,
                    "prepared": True,
                    "variant": variant,
                    "model_alias": model_alias,
                    "model_dir": str(model_dir),
                    "public_url": public_url,
                    "gpu_info": gpu_info,
                }
                print(f"{RESULT_PREFIX}{json.dumps(res, ensure_ascii=False)}", flush=True)
                return 0
            build_xolotl_supervisor_spec(cfg, model_dir, engram_dir, backend_port, variant=variant)
    else:
        write_bootstrap_state("downloading_model", f"正在校验/下载 {variant}...")
        llama_bin, lib_dir = install_llama_cpp(cuda_ver)
        first_shard, mmproj_path, hybrid_offload = stage_variant_weights(cfg)
        build_llama_supervisor_spec(llama_bin, lib_dir, first_shard, mmproj_path, hybrid_offload, cfg, backend_port)

    saved_to_drive = False
    if bool(cfg.get("save_to_drive", False)):
        if is_drive_mounted():
            write_bootstrap_state("saving_to_drive", "正在将模型与引擎保存至 Google Drive...")
            drive_cache, copied = sync_cache_to_drive(cfg)
            saved_to_drive = True
            log(f"Saved {len(copied)} file(s) to Google Drive: {drive_cache}")
        else:
            log("Warning: save_to_drive=True, but /content/drive is not mounted; skipping Drive save.")

    load_after_save = str(cfg.get("load_after_save", "ask")).strip().lower()
    if "auto_start_engine" in cfg:
        should_start = bool(cfg.get("auto_start_engine"))
    else:
        should_start = (not bool(cfg.get("save_to_drive", False))) or (load_after_save == "yes")

    if should_start:
        write_bootstrap_state("engine_loading", "引擎已在后台由控制面拉起加载，可在 Web 面板实时查看进度")
        start_res = trigger_supervisor_start(port, cfg["api_key"])
        log(f"Supervisor launched engine asynchronously: {start_res}")
        engine_state = start_res.get("state", "loading")
    else:
        write_bootstrap_state("saved_waiting_load", "模型已下载并完成保存，等待你确认是否立即加载引擎（也可点击右上角【启动引擎】）")
        log("Engine auto-start skipped (waiting for user confirmation after Drive save).")
        engine_state = "stopped"

    res = {
        "ok": True,
        "variant": variant,
        "model_alias": model_alias,
        "ctx_size": int(cfg.get("ctx_size", 1048576)),
        "public_url": public_url,
        "api_key": cfg["api_key"],
        "gpu_info": gpu_info,
        "engine_state": engine_state,
        "saved_to_drive": saved_to_drive,
    }
    print(f"{RESULT_PREFIX}{json.dumps(res, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"{RESULT_PREFIX}{json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False)}", flush=True)
        sys.exit(1)
