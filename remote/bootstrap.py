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
MODEL_ROOT = Path("/content/fast_deepseek")
SERVER_LOG = Path("/tmp/ds41_server.log")
PROXY_SCRIPT = Path("/tmp/colab_ds41_proxy.py")
PROXY_LOG = Path("/tmp/ds41_proxy.log")
TUNNEL_LOG = Path("/tmp/ds41_tunnel.log")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
NGROK_BIN = Path("/usr/local/bin/ngrok")

VARIANTS: dict[str, dict[str, Any]] = {
    "abiray-gsq-iq2xxs": {
        "repo": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF",
        "hf_prefix": "",
        "shards": [
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00004.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00004.gguf",
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00004.gguf",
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
    for pat in ("llama-server", "colab_ds41_proxy.py", "cloudflared tunnel", "ngrok http"):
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


def start_llama_server(
    llama_bin: Path,
    lib_dir: Path,
    first_shard: Path,
    mmproj_path: Path | None,
    hybrid_offload: bool,
    cfg: dict[str, Any],
    backend_port: int,
) -> subprocess.Popen[str]:
    ctx_size = int(cfg.get("ctx_size", 131072))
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

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    log(f"Starting llama-server (ctx={ctx_size}, hybrid_offload={hybrid_offload}, vision={bool(mmproj_path)})...")
    log_f = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
            raise RuntimeError(f"llama-server exited early (code={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{backend_port}/health", timeout=2) as resp:
                if resp.status == 200:
                    log("llama-server is ready.")
                    return proc
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError("Timed out waiting for llama-server /health")


PROXY_SOURCE = r'''#!/usr/bin/env python3
"""Authenticated proxy + SSE monitor dashboard for DeepSeek-V4.1-Flash on Colab G4."""

import hashlib
import hmac
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LISTEN_PORT = int(sys.argv[1])
BACKEND_PORT = int(sys.argv[2])
API_KEY = os.environ.get("COLAB_DS41_API_KEY", "")
VARIANT = os.environ.get("COLAB_DS41_VARIANT", "abiray-gsq-iq2xxs")
MODEL_ALIAS = os.environ.get("COLAB_DS41_MODEL_ALIAS", "DeepSeek-V4.1-Flash")
SERVER_LOG = Path("/tmp/ds41_server.log")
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
<title>Colab DeepSeek-V4.1-Flash 实时监控台</title>
<style>
  :root, :root[data-theme="dark"] { --bg:#090d14; --card:#111824; --card2:#161f2e; --bd:#223047; --tx:#e6edf7; --mut:#8b9bb4; --acc:#38bdf8; --ok:#34d399; --err:#f87171; --bar:#1e293b; --in:#090d14; }
  :root[data-theme="light"] { --bg:#f4f7fb; --card:#ffffff; --card2:#f8fafc; --bd:#dbe3ef; --tx:#0f172a; --mut:#64748b; --acc:#0284c7; --ok:#059669; --err:#dc2626; --bar:#e2e8f0; --in:#ffffff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-variant-numeric:tabular-nums; background:var(--bg); color:var(--tx); }
  .wrap { max-width:1280px; margin:0 auto; padding:18px; }
  .top { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:14px; }
  .btn, select { background:var(--card2); color:var(--tx); border:1px solid var(--bd); padding:6px 12px; border-radius:8px; font-size:12.5px; cursor:pointer; }
  .btn-pri { background:#0284c7; border-color:#0284c7; color:#fff; }
  .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:12px; margin-bottom:12px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:14px 16px; }
  .k { color:var(--mut); font-size:12px; margin-bottom:4px; }
  .v { font-size:20px; font-weight:700; }
  .sub { color:var(--mut); font-size:12px; margin-top:6px; }
  .bar { height:6px; background:var(--bar); border-radius:4px; overflow:hidden; margin-top:6px; }
  .bar > div { height:100%; background:linear-gradient(90deg,var(--acc),var(--ok)); transition:width .3s; }
  pre { margin:0; max-height:360px; overflow:auto; font-size:11.5px; color:var(--mut); white-space:pre-wrap; word-break:break-all; }
  .login { max-width:400px; margin:14vh auto; background:var(--card); border:1px solid var(--bd); border-radius:14px; padding:26px; }
  input[type=password] { width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--bd); background:var(--in); color:var(--tx); font-size:14px; margin:12px 0; }
  .hide { display:none !important; }
  .ok { color:var(--ok); } .err { color:var(--err); } .acc { color:var(--acc); }
</style>
</head>
<body>
<div id="loginView" class="login hide">
  <div style="font-size:18px;font-weight:700;margin-bottom:6px;">Colab DeepSeek-V4.1-Flash 实时监控台</div>
  <div class="k">请输入 API Token 登录查看 GPU、内存与推理日志</div>
  <input id="tok" type="password" placeholder="sk-ds41-..." onkeydown="if(event.key==='Enter')doLogin()">
  <button class="btn btn-pri" style="width:100%;padding:10px;" onclick="doLogin()">登录面板</button>
  <div id="lerr" class="sub err"></div>
</div>
<div id="appView" class="wrap hide">
  <div class="top">
    <div style="font-size:18px;font-weight:700;">Colab DeepSeek-V4.1-Flash 实时监控台 <span id="vBadge" class="acc" style="font-size:13px;"></span></div>
    <div style="display:flex;gap:8px;align-items:center;">
      <select id="themeSel" onchange="setTheme(this.value)">
        <option value="system">跟随系统</option>
        <option value="light">亮色</option>
        <option value="dark">暗色</option>
      </select>
      <button id="testBtn" class="btn btn-pri" onclick="quickTest()">一键测速</button>
      <button class="btn" onclick="doLogout()">退出</button>
    </div>
  </div>
  <div class="grid4">
    <div class="card"><div class="k">GPU 显存 &amp; 算力</div><div id="gMem" class="v">--</div><div class="bar"><div id="gBar" style="width:0%"></div></div><div id="gSub" class="sub">--</div></div>
    <div class="card"><div class="k">DDR5 内存 &amp; 磁盘</div><div id="hMem" class="v">--</div><div class="bar"><div id="hBar" style="width:0%"></div></div><div id="hSub" class="sub">--</div></div>
    <div class="card"><div class="k">模型与上下文</div><div id="mInfo" class="v">--</div><div id="mSub" class="sub">--</div></div>
    <div class="card"><div class="k">一键测速结果</div><div id="tRes" class="v ok">--</div><div id="tSub" class="sub">点击右上角一键测速</div></div>
  </div>
  <div class="card"><div class="k">llama-server 实时日志</div><pre id="logBox"></pre></div>
</div>
<script>
const tm = window.matchMedia("(prefers-color-scheme: dark)");
function applyTheme(m) {
  const r = m === "system" ? (tm.matches ? "dark" : "light") : m;
  document.documentElement.setAttribute("data-theme", r);
  const s = document.getElementById("themeSel"); if (s) s.value = m;
}
function setTheme(m) { localStorage.setItem("ds41_theme", m); applyTheme(m); }
applyTheme(localStorage.getItem("ds41_theme") || "system");
async function doLogin() {
  const r = await fetch("/api/panel/login", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ token:document.getElementById("tok").value.trim() }) });
  if (!r.ok) { document.getElementById("lerr").textContent = "Token 不正确"; return; }
  initApp();
}
async function doLogout() { await fetch("/api/panel/logout", { method:"POST" }); location.reload(); }
async function quickTest() {
  const btn = document.getElementById("testBtn"); btn.disabled = true; btn.textContent = "测速中...";
  const t0 = performance.now();
  try {
    const r = await fetch("/v1/chat/completions", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ model:"DeepSeek-V4.1-Flash", messages:[{role:"user",content:"Count 1 to 20 in JSON array only."}], max_tokens:128, stream:false }) });
    const d = await r.json(); const dt = ((performance.now()-t0)/1000).toFixed(2); const tok = d?.usage?.completion_tokens || 0;
    document.getElementById("tRes").textContent = (tok/Number(dt)).toFixed(1) + " tok/s";
    document.getElementById("tSub").textContent = tok + " tok / " + dt + "s";
  } catch (e) { document.getElementById("tSub").textContent = e.message; }
  finally { btn.disabled = false; btn.textContent = "一键测速"; }
}
function render(d) {
  document.getElementById("vBadge").textContent = "[" + d.variant + "]";
  if (d.gpu) {
    const pct = ((d.gpu.mem_used_mib/d.gpu.mem_total_mib)*100).toFixed(1);
    document.getElementById("gMem").textContent = (d.gpu.mem_used_mib/1024).toFixed(1) + " / " + (d.gpu.mem_total_mib/1024).toFixed(1) + " GiB (" + pct + "%)";
    document.getElementById("gBar").style.width = pct + "%";
    document.getElementById("gSub").textContent = d.gpu.name + " · GPU " + d.gpu.util_gpu + "% · " + d.gpu.temp_c + "°C · " + d.gpu.power_w + "W";
  }
  if (d.host) {
    const hp = ((d.host.used_gib/d.host.total_gib)*100).toFixed(1);
    document.getElementById("hMem").textContent = d.host.used_gib + " / " + d.host.total_gib + " GiB (" + hp + "%)";
    document.getElementById("hBar").style.width = hp + "%";
    document.getElementById("hSub").textContent = "磁盘剩余 " + d.host.disk_free_gib + " / " + d.host.disk_total_gib + " GiB";
  }
  document.getElementById("mInfo").textContent = d.model_alias;
  document.getElementById("mSub").textContent = "Variant: " + d.variant;
  document.getElementById("logBox").textContent = (d.logs || []).join("\\n");
}
function initApp() {
  document.getElementById("loginView").classList.add("hide");
  document.getElementById("appView").classList.remove("hide");
  const es = new EventSource("/api/panel/stream");
  es.onmessage = (ev) => { try { render(JSON.parse(ev.data)); } catch {} };
}
(async () => {
  const r = await fetch("/api/panel/snapshot", { cache:"no-store" });
  if (r.status === 401) document.getElementById("loginView").classList.remove("hide");
  else { render(await r.json()); initApp(); }
})();
</script>
</body>
</html>
"""


def read_gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=2,
        ).strip().splitlines()
        if out:
            p = [x.strip() for x in out[0].split(",")]
            if len(p) >= 6:
                return {"name": p[0], "util_gpu": float(p[1]), "mem_used_mib": float(p[2]), "mem_total_mib": float(p[3]), "power_w": float(p[4]), "temp_c": float(p[5])}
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
        tot, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
        gb = 1024 ** 3
        du = shutil.disk_usage("/content" if Path("/content").exists() else "/")
        return {"total_gib": round(tot/gb, 1), "used_gib": round(max(0, tot-avail)/gb, 1), "disk_free_gib": round(du.free/gb, 1), "disk_total_gib": round(du.total/gb, 1)}
    except Exception:
        return None


def collect_snapshot():
    logs = SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-80:] if SERVER_LOG.exists() else []
    return {"ok": True, "variant": VARIANT, "model_alias": MODEL_ALIAS, "gpu": read_gpu_info(), "host": read_host_info(), "logs": logs}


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
                        ctx_len = int(item.get("max_model_len") or (item.get("meta") or {}).get("n_ctx") or 131072)
                        max_out = min(131072, ctx_len)
                        for fk, fv in (("context_length", ctx_len), ("max_output_tokens", max_out), ("max_completion_tokens", max_out)):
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
        path_only = self.path.split("?", 1)[0]
        if path_only == "/__proxy_health":
            self._send_json(200, {"ok": True})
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
                    time.sleep(1.5)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        if (path_only.startswith("/v1/") or path_only == "/props") and not self._is_authorized():
            self._send_json(401, {"error": {"code": 401, "message": "Invalid API Key"}})
            return

        ln = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(ln) if ln > 0 else b""
        fwd = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS and k.lower() != "content-length"}
        if body or self.command in ("POST", "PUT", "PATCH"):
            fwd["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=600)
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
                while True:
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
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


def start_proxy(port: int, backend_port: int, api_key: str, variant: str, model_alias: str) -> subprocess.Popen[str]:
    PROXY_SCRIPT.write_text(PROXY_SOURCE, encoding="utf-8")
    PROXY_SCRIPT.chmod(0o755)
    log_f = open(PROXY_LOG, "w", encoding="utf-8")
    env = os.environ.copy()
    env["COLAB_DS41_API_KEY"] = api_key
    env["COLAB_DS41_VARIANT"] = variant
    env["COLAB_DS41_MODEL_ALIAS"] = model_alias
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


def main() -> int:
    cfg = load_config()
    kill_existing_processes()
    gpu_info, cuda_ver = detect_gpu_and_cuda()
    log(f"GPU: {gpu_info} | CUDA: {cuda_ver}")
    llama_bin, lib_dir = install_llama_cpp(cuda_ver)
    first_shard, mmproj_path, hybrid_offload = stage_variant_weights(cfg)
    port = int(cfg.get("port", 8000))
    backend_port = port + 1
    start_llama_server(llama_bin, lib_dir, first_shard, mmproj_path, hybrid_offload, cfg, backend_port)
    variant = str(cfg.get("variant", "abiray-gsq-iq2xxs"))
    model_alias = str(cfg.get("model_alias", "DeepSeek-V4.1-Flash")).strip() or "DeepSeek-V4.1-Flash"
    start_proxy(port, backend_port, cfg["api_key"], variant, model_alias)
    public_url = start_tunnel(cfg)
    res = {
        "ok": True,
        "variant": variant,
        "model_alias": model_alias,
        "ctx_size": int(cfg.get("ctx_size", 131072)),
        "public_url": public_url,
        "api_key": cfg["api_key"],
        "gpu_info": gpu_info,
    }
    print(f"{RESULT_PREFIX}{json.dumps(res, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"{RESULT_PREFIX}{json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False)}", flush=True)
        sys.exit(1)
