# DeepSeek-V4.1-Flash (748B) Colab G4 一键启动器

面向 **Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell 96GB` + `177GB DDR5 RAM` + `236GB NVMe`)** 的零依赖一键部署工具，支持 748B `DeepSeek-V4.1-Flash-1017` 三大 2-bit 量化方案及自定义 Hugging Face GGUF 仓库，自带 Token 鉴权反代、SSE 实时监控台与 Cloudflare 隧道。

---

## 为什么 `MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored` 原仓无法直接在单卡 G4 跑？

经实测核对，`MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored` 原仓库是 **48 个 FP8 Safetensors 分片，总体积 `475.26 GiB`**。单台 Colab G4 仅有 `96 GB` 显存、`177 GB` 内存与 `236 GB` 本地 NVMe 磁盘，物理容量装不下 FP8 原重。

要在单卡 G4 上无 Swap 流畅运行 **748B Uncensored / Coding 满血体验**，必须使用 **2-bit GGUF（`IQ2_XXS` / `UD-IQ2_XXS`）**：

| 方案 (`variant`) | 引擎 | Hugging Face 仓库 | 权重体积 | 内存/显存分布 | 特点与推荐场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`xolotl-xq-v4-uncensored`** *(默认，满血无限制推荐)* | **Xolotl (Strata)** | `IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored` | **151.8 GiB** (`v4`) + `5.27 GiB` DSpark + `103 GiB` `/dev/shm` Engram | 96GB VRAM + 48GB Pinned RAM + 103GB 内存盘满血 Engram | **最热 1,056 专家保留原版无损 MXFP4 + Rank-2 无限制编辑 + DSpark MTP 投机加速 + 纯内存零延迟 Engram** |
| **`abiray-gsq-iq2xxs`** *(纯本地无删减)* | `llama.cpp` | `Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF` | **129.1 GiB** (5 分片) | ~90 GB VRAM + ~39 GB RAM | Uncensored / Abliterated 无删减 GSQ-RCO 量化 |
| **`ista-coder-iq2xxs`** *(最高速度 54.6 tok/s)* | `llama.cpp` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF` | **72.12 GB** (+可选 103 GB Engram) | 72.1 GB 全锁 96GB VRAM | 主干 100% 常驻显存，代码基准最强 |
| **`unsloth-ud-iq2xxs`** | `llama.cpp` | `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` (`UD-IQ2_XXS`) | **165.30 GB** (5 分片) | ~90 GB VRAM + ~75 GB RAM | Unsloth Dynamic V3.1 重要度矩阵量化 |
| **`custom`** | `llama.cpp` | 任意 HF GGUF 仓库（含 MoonMath 2-bit 衍生量化） | 自动探测 | 自动混合卸载 | 填入 `custom_repo` 与 `custom_quant` 自动拉取 |

---

## 快速开始

### 方式一：Google Colab Notebook 一键运行
1. 打开 [`colab_deepseek_v41_launcher.ipynb`](./colab_deepseek_v41_launcher.ipynb)，运行时选择 **G4 GPU**。
2. 选择 `VARIANT`（默认 `xolotl-xq-v4-uncensored`，自动挂载 Google Drive 存放 203 GB 满血 Engram），可选填入 `API_KEY` 与 `CLOUDFLARED_TOKEN`/`CLOUDFLARED_PUBLIC_URL`，点击 **全部运行**。

### 方式二：本机零依赖 CLI
```powershell
Copy-Item config.example.json config.local.json
node launcher.mjs start [--variant xolotl-xq-v4-uncensored|abiray-gsq-iq2xxs|ista-coder-iq2xxs|unsloth-ud-iq2xxs|custom] [--prepare-only] [--vision]
node launcher.mjs status
node launcher.mjs chat "你好，请介绍一下你自己"
node launcher.mjs stop
```
