#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline/promises';
import { stdin as input, stdout as output } from 'node:process';
import { fileURLToPath } from 'node:url';
import { colabPanel, executeRemoteBootstrap } from './lib/colab-client.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DEFAULT_CONFIG_PATH = path.join(__dirname, 'config.local.json');
const EXAMPLE_CONFIG_PATH = path.join(__dirname, 'config.example.json');
const STATE_PATH = path.join(__dirname, 'state.json');
const BOOTSTRAP_PATH = path.join(__dirname, 'remote', 'bootstrap.py');

export function parseCliArgs(argv) {
  const args = argv.slice(2);
  const command = args[0] && !args[0].startsWith('--') ? args[0] : 'help';
  const flags = {};
  const positionals = [];

  for (let i = command === 'help' && (!args[0] || args[0].startsWith('--')) ? 0 : 1; i < args.length; i += 1) {
    const token = args[i];
    if (!token.startsWith('--')) {
      positionals.push(token);
      continue;
    }
    const eqIdx = token.indexOf('=');
    if (eqIdx !== -1) {
      flags[token.slice(2, eqIdx)] = token.slice(eqIdx + 1);
    } else {
      const k = token.slice(2);
      const next = args[i + 1];
      if (next !== undefined && !next.startsWith('--')) {
        flags[k] = next;
        i += 1;
      } else {
        flags[k] = true;
      }
    }
  }
  return { command, positionals, flags };
}

export function mergeConfig(exampleCfg, localCfg, flags = {}) {
  const merged = { ...(exampleCfg || {}), ...(localCfg || {}) };
  if (flags.variant) merged.variant = String(flags.variant);
  if (flags['custom-repo']) merged.custom_repo = String(flags['custom-repo']);
  if (flags['custom-quant']) merged.custom_quant = String(flags['custom-quant']);
  if (flags['model-alias']) merged.model_alias = String(flags['model-alias']);
  if (flags.ctx) merged.ctx_size = Number(flags.ctx);
  if (flags.vision !== undefined) merged.vision = String(flags.vision) !== 'false' && flags.vision !== false;
  if (flags['full-engram'] !== undefined) merged.full_engram = String(flags['full-engram']) !== 'false' && flags['full-engram'] !== false;
  if (flags['engram-dir']) merged.engram_dir = String(flags['engram-dir']);
  if (flags['drive-cache-dir']) merged.drive_cache_dir = String(flags['drive-cache-dir']);
  if (flags['save-to-drive'] !== undefined) merged.save_to_drive = String(flags['save-to-drive']) !== 'false' && flags['save-to-drive'] !== false;
  if (flags['load-after-save'] !== undefined) merged.load_after_save = String(flags['load-after-save']).toLowerCase();
  if (flags['arena-gib']) merged.arena_gib = Number(flags['arena-gib']);
  if (flags['fast-mode'] !== undefined) merged.fast_mode = String(flags['fast-mode']) !== 'false' && flags['fast-mode'] !== false;
  if (flags['prompt-batch']) merged.prompt_batch = Number(flags['prompt-batch']);
  if (flags.dspark !== undefined) merged.dspark = String(flags.dspark) !== 'false' && flags.dspark !== false;
  if (flags['prepare-only'] !== undefined) merged.prepare_only = String(flags['prepare-only']) !== 'false' && flags['prepare-only'] !== false;
  if (flags.tunnel) merged.tunnel = String(flags.tunnel);
  if (flags.port) merged.port = Number(flags.port);
  if (flags['api-key']) merged.api_key = String(flags['api-key']);
  if (flags['hf-token']) merged.hf_token = String(flags['hf-token']);
  if (flags['cf-token']) merged.cloudflared_token = String(flags['cf-token']);
  if (flags['cf-url']) merged.cloudflared_public_url = String(flags['cf-url']);
  if (flags['wait-minutes']) merged.wait_minutes = Number(flags['wait-minutes']);

  merged.accelerator = 'G4';
  if (!merged.variant) merged.variant = 'abiray-coder-uncensored-iq2xxs';
  if (!merged.ctx_size) merged.ctx_size = 1048576;
  if (merged.fast_mode === undefined) merged.fast_mode = true;
  if (!merged.prompt_batch) merged.prompt_batch = 4096;
  if (!merged.drive_cache_dir) merged.drive_cache_dir = '/content/drive/MyDrive/DeepSeek-V4.1-Flash/cache';
  if (merged.save_to_drive === undefined) merged.save_to_drive = false;
  if (!merged.load_after_save) merged.load_after_save = 'ask';
  return merged;
}

function readJsonIfExists(filePath, fallback = {}) {
  if (!fs.existsSync(filePath)) return fallback;
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function matchRuntimeAccelerator(rt, targetAcc) {
  const acc = String(rt?.runtimeSpec?.accelerator || rt?.accelerator || '').toUpperCase();
  return acc === String(targetAcc).toUpperCase();
}

async function acquireRuntime(cfg) {
  const ov = await colabPanel.overview(true);
  const runtimes = Array.isArray(ov?.runtimes) ? ov.runtimes : [];
  const existing = runtimes.find((rt) => matchRuntimeAccelerator(rt, cfg.accelerator));
  if (existing && existing.connectionInfo?.url) {
    console.log(`[colab] 复用已有 ${cfg.accelerator} 实例: ${existing.name}`);
    return existing;
  }

  console.log(`[colab] 正在排队申请 ${cfg.accelerator} (${cfg.shape}) 实例...`);
  await colabPanel.sniperStart({
    accelerator: cfg.accelerator,
    shape: cfg.shape,
    interval: cfg.sniper_interval,
  });

  const waitMinutes = Math.max(1, Number(cfg.wait_minutes || 120));
  const deadline = Date.now() + waitMinutes * 60 * 1000;
  try {
    while (Date.now() < deadline) {
      await sleep(5000);
      const curOv = await colabPanel.overview(true);
      const found = (curOv?.runtimes || []).find((rt) => matchRuntimeAccelerator(rt, cfg.accelerator) && rt.connectionInfo?.url);
      if (found) return found;
    }
    throw new Error(`等待 ${cfg.accelerator} 超时`);
  } finally {
    try { await colabPanel.sniperStop(); } catch {}
  }
}

async function cmdStart(flags) {
  const cfgPath = flags.config ? path.resolve(String(flags.config)) : DEFAULT_CONFIG_PATH;
  const cfg = mergeConfig(readJsonIfExists(EXAMPLE_CONFIG_PATH, {}), readJsonIfExists(cfgPath, {}), flags);
  const rt = await acquireRuntime(cfg);
  const bootstrapSource = fs.readFileSync(BOOTSTRAP_PATH, 'utf8');

  console.log(`[remote] 正在部署 DeepSeek-V4.1-Flash (${cfg.variant}, ctx=${cfg.ctx_size})...`);
  const askLoadAfterSave = Boolean(cfg.save_to_drive) && String(cfg.load_after_save || 'ask') === 'ask';
  const remoteCfg = {
    ...cfg,
    auto_start_engine: !cfg.save_to_drive || String(cfg.load_after_save || 'ask') === 'yes',
  };
  const { result } = await executeRemoteBootstrap({
    conn: rt.connectionInfo,
    bootstrapSource,
    configObj: remoteCfg,
    timeoutMs: 3600_000,
  });

  const state = {
    updatedAt: new Date().toISOString(),
    runtimeName: rt.name,
    endpoint: rt.endpoint,
    accelerator: cfg.accelerator,
    variant: result.variant,
    model_alias: result.model_alias,
    ctx_size: result.ctx_size || cfg.ctx_size,
    prepared: Boolean(result.prepared),
    public_url: result.public_url || '',
    api_key: result.api_key || '',
    gpu_info: result.gpu_info,
  };
  fs.writeFileSync(STATE_PATH, JSON.stringify(state, null, 2), 'utf8');
  if (result.prepared) {
    console.log(`\n本地预拉取/编译完成！模型目录: ${result.model_dir}`);
    return;
  }

  console.log(`\nWeb 控制面已上线: ${state.public_url} | Key: ${state.api_key}`);
  if (askLoadAfterSave && state.public_url && state.api_key) {
    if (process.stdin.isTTY) {
      const rl = readline.createInterface({ input, output });
      try {
        const ans = (await rl.question('\n模型已下载并保存至 Google Drive，是否现在加载并启动推理引擎？[Y/n]: ')).trim().toLowerCase();
        if (ans === '' || ans === 'y' || ans === 'yes') {
          const r = await fetch(`${state.public_url.replace(/\/$/, '')}/api/panel/engine/start`, {
            method: 'POST',
            headers: { Authorization: `Bearer ${state.api_key}` },
            signal: AbortSignal.timeout(15_000),
          });
          console.log('[engine] 已触发加载引擎:', await r.json());
        } else {
          console.log(`[engine] 暂不加载引擎。你可以随时打开 ${state.public_url} 点击右上角【启动引擎】。`);
        }
      } finally {
        rl.close();
      }
    } else {
      console.log(`[engine] 模型已保存至 Google Drive，当前处于等待加载状态。可打开 ${state.public_url} 点击【启动引擎】，或使用 --load-after-save=yes 自动加载。`);
    }
  } else if (cfg.save_to_drive && String(cfg.load_after_save) === 'no') {
    console.log(`[engine] 已保存至 Google Drive 且暂不加载。随时可打开 ${state.public_url} 点击【启动引擎】。`);
  } else {
    console.log(`部署完成！API Base: ${state.public_url}/v1 | Key: ${state.api_key}`);
  }
}

async function cmdStatus() {
  const state = readJsonIfExists(STATE_PATH, null);
  if (!state?.public_url) throw new Error('未找到 state.json，请先执行 node launcher.mjs start');
  const res = await fetch(`${state.public_url.replace(/\/$/, '')}/api/panel/snapshot`, {
    headers: { Authorization: `Bearer ${state.api_key}` },
    signal: AbortSignal.timeout(15_000),
  });
  console.log(JSON.stringify(await res.json(), null, 2));
}

async function cmdChat(positionals, flags) {
  const state = readJsonIfExists(STATE_PATH, null);
  if (!state?.public_url) throw new Error('未找到 state.json');
  const prompt = positionals.join(' ').trim();
  if (!prompt) throw new Error('用法: node launcher.mjs chat "你的问题"');
  const res = await fetch(`${state.public_url.replace(/\/$/, '')}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${state.api_key}` },
    body: JSON.stringify({
      model: state.model_alias || 'DeepSeek-V4.1-Flash',
      messages: [{ role: 'user', content: prompt }],
      max_tokens: Number(flags['max-tokens'] || 2048),
      stream: false,
    }),
    signal: AbortSignal.timeout(180_000),
  });
  const data = await res.json();
  console.log(data?.choices?.[0]?.message?.content || JSON.stringify(data));
}

async function cmdStop() {
  const state = readJsonIfExists(STATE_PATH, null);
  const ov = await colabPanel.overview(true);
  const runtimes = Array.isArray(ov?.runtimes) ? ov.runtimes : [];
  const target = (state?.runtimeName && runtimes.find((r) => r.name === state.runtimeName))
    || runtimes.find((r) => matchRuntimeAccelerator(r, 'G4'));
  if (!target) {
    console.log('[colab] 当前无运行中的 G4 实例。');
    return;
  }
  await colabPanel.runtimeDelete(target.name);
  console.log(`[colab] 已释放实例: ${target.name}`);
}

async function cmdBackupDrive(flags) {
  const cfgPath = flags.config ? path.resolve(String(flags.config)) : DEFAULT_CONFIG_PATH;
  const cfg = mergeConfig(readJsonIfExists(EXAMPLE_CONFIG_PATH, {}), readJsonIfExists(cfgPath, {}), flags);
  cfg.backup_to_drive = true;
  const ov = await colabPanel.overview(true);
  const runtimes = Array.isArray(ov?.runtimes) ? ov.runtimes : [];
  const rt = runtimes.find((r) => matchRuntimeAccelerator(r, cfg.accelerator) && r.connectionInfo?.url);
  if (!rt) throw new Error('未找到运行中的 G4 实例，无法执行 Drive 备份');
  console.log(`[backup] 正在将模型、Engram 与引擎备份至 Google Drive (${cfg.drive_cache_dir})...`);
  const bootstrapSource = fs.readFileSync(BOOTSTRAP_PATH, 'utf8');
  const { result } = await executeRemoteBootstrap({
    conn: rt.connectionInfo,
    bootstrapSource,
    configObj: cfg,
    timeoutMs: 3600_000,
  });
  console.log('[backup] 结果:', JSON.stringify(result));
}

async function main() {
  const { command, positionals, flags } = parseCliArgs(process.argv);
  if (command === 'start') await cmdStart(flags);
  else if (command === 'backup-drive') await cmdBackupDrive(flags);
  else if (command === 'status') await cmdStatus();
  else if (command === 'chat') await cmdChat(positionals, flags);
  else if (command === 'stop') await cmdStop();
  else console.log('用法: node launcher.mjs <start|backup-drive|status|chat|stop>');
}

const isEntry = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isEntry) {
  main().catch((err) => {
    console.error(`[error] ${err?.message || err}`);
    process.exit(1);
  });
}
