import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseCliArgs, mergeConfig } from '../launcher.mjs';
import { extractLauncherResult } from '../lib/colab-client.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

test('parseCliArgs parses variant, xolotl flags, custom-repo, and vision flags', () => {
  const parsed = parseCliArgs([
    'node', 'launcher.mjs', 'start',
    '--variant=xolotl-xq-v4-uncensored',
    '--engram-dir', '/content/drive/MyDrive/ds41/engram',
    '--arena-gib=110',
    '--dspark', 'true',
    '--prepare-only', 'true',
    '--vision', 'true',
  ]);
  assert.equal(parsed.command, 'start');
  assert.equal(parsed.flags.variant, 'xolotl-xq-v4-uncensored');
  assert.equal(parsed.flags['engram-dir'], '/content/drive/MyDrive/ds41/engram');
  assert.equal(parsed.flags['arena-gib'], '110');
  assert.equal(parsed.flags.dspark, 'true');
  assert.equal(parsed.flags['prepare-only'], 'true');
  assert.equal(parsed.flags.vision, 'true');
});

test('mergeConfig defaults to xolotl-xq-v4-uncensored and locks G4', () => {
  const ex = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.example.json'), 'utf8'));
  const cfg = mergeConfig(ex, { accelerator: 'A100', api_key: 'sk-ds41-test' }, {});
  assert.equal(cfg.accelerator, 'G4');
  assert.equal(cfg.variant, 'abiray-coder-uncensored-iq2xxs');
  assert.equal(cfg.ctx_size, 1048576);
  assert.equal(cfg.arena_gib, 0);
  assert.equal(cfg.drive_cache_dir, '/content/drive/MyDrive/DeepSeek-V4.1-Flash/cache');
  assert.equal(cfg.save_to_drive, false);
  assert.equal(cfg.load_after_save, 'ask');
  assert.equal(cfg.fast_mode, true);
  assert.equal(cfg.prompt_batch, 4096);
  assert.equal(cfg.engram_mode, 'iq4nl-ram');
  assert.equal(cfg.dspark, true);
  assert.equal(cfg.prepare_only, false);
});

test('extractLauncherResult extracts __COLAB_DS41_RESULT__ JSON', () => {
  const out = 'ready\n__COLAB_DS41_RESULT__={"ok":true,"variant":"abiray-gsq-iq2xxs"}\n';
  assert.deepEqual(extractLauncherResult(out), { ok: true, variant: 'abiray-gsq-iq2xxs' });
});

test('colab_deepseek_v41_launcher.ipynb is valid nbformat 4 and synced with remote/bootstrap.py', () => {
  const nb = JSON.parse(fs.readFileSync(path.join(ROOT, 'colab_deepseek_v41_launcher.ipynb'), 'utf8'));
  assert.equal(nb.nbformat, 4);
  const cell2 = nb.cells[1].source.join('');
  const m = cell2.match(/BOOT_B64 = "([^"]+)"/);
  assert.ok(m, 'BOOT_B64 should be present in Cell 2');
  const decoded = Buffer.from(m[1], 'base64').toString('utf8');
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  assert.equal(decoded, bootPy);
});

test('bootstrap.py configures Xolotl XQ-V4 uncensored, Abiray uncensored, ISTA Coder, Unsloth, and SSE monitor', () => {
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  assert.match(bootPy, /IndrasMirror\/DeepSeek-V4\.1-Flash-1017-XQ-Uncensored/);
  assert.match(bootPy, /Abiray\/DeepSeek-V4\.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF/);
  assert.match(bootPy, /Abiray\/DeepSeek-V4\.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF/);
  assert.match(bootPy, /DeepSeek-V4\.1-Flash-1017-GSQ-RCO-IQ2_XXS-00005-of-00006\.gguf/);
  assert.match(bootPy, /ISTA-DASLab\/DeepSeek-V4\.1-Flash-1017-GSQ-RCO-Coder-GGUF/);
  assert.match(bootPy, /unsloth\/DeepSeek-V4\.1-Flash-1017-GGUF/);
  assert.match(bootPy, /\/api\/panel\/stream/);
  assert.match(bootPy, /\/api\/panel\/health/);
  assert.match(bootPy, /\/api\/panel\/engine\/start/);
  assert.match(bootPy, /V41-XQ-1017-v4\.fast\.list/);
  assert.match(bootPy, /STRATA_SERVE_KEEP_MAX/);
  assert.match(bootPy, /backup_to_drive/);
  assert.match(bootPy, /fast_copy_file/);
  assert.match(bootPy, /max_output_tokens/);
});

test('PANEL_HTML embedded JavaScript parses cleanly', () => {
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  const m = bootPy.match(/PANEL_HTML = """[\s\S]*?<script>([\s\S]*?)<\/script>/);
  assert.ok(m, 'PANEL_HTML <script> block should exist');
  const js = m[1].replace(/\\\\n/g, '\\n').replace(/\\'/g, "'").replace(/\\"/g, '"');
  assert.doesNotThrow(() => new Function(js));
});
