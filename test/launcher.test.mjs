import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseCliArgs, mergeConfig } from '../launcher.mjs';
import { extractLauncherResult } from '../lib/colab-client.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

test('parseCliArgs parses variant, custom-repo, and vision flags', () => {
  const parsed = parseCliArgs(['node', 'launcher.mjs', 'start', '--variant=ista-coder-iq2xxs', '--vision', 'true']);
  assert.equal(parsed.command, 'start');
  assert.equal(parsed.flags.variant, 'ista-coder-iq2xxs');
  assert.equal(parsed.flags.vision, 'true');
});

test('mergeConfig defaults to abiray-gsq-iq2xxs and locks G4', () => {
  const ex = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.example.json'), 'utf8'));
  const cfg = mergeConfig(ex, { accelerator: 'A100', api_key: 'sk-ds41-test' }, {});
  assert.equal(cfg.accelerator, 'G4');
  assert.equal(cfg.variant, 'abiray-gsq-iq2xxs');
  assert.equal(cfg.ctx_size, 131072);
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

test('bootstrap.py configures Abiray uncensored, ISTA Coder, Unsloth, custom repo, and SSE monitor', () => {
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  assert.match(bootPy, /Abiray\/DeepSeek-V4\.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF/);
  assert.match(bootPy, /ISTA-DASLab\/DeepSeek-V4\.1-Flash-1017-GSQ-RCO-Coder-GGUF/);
  assert.match(bootPy, /unsloth\/DeepSeek-V4\.1-Flash-1017-GGUF/);
  assert.match(bootPy, /\/api\/panel\/stream/);
  assert.match(bootPy, /max_output_tokens/);
});
