#!/usr/bin/env node
import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const [, , cmd = 'help', ...rest] = process.argv;

function sh(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { stdio: 'inherit', ...opts });
  return r.status === 0;
}
function usage() {
  console.log(`quantuminfer — bootstrap quantumInfer research engine and production vLLM plugin

Usage:
  quantuminfer install [dir]   copy the engine source tree (default: ./quantumInfer)
  quantuminfer doctor          check python3, modal, and git availability
  quantuminfer bench [dir]     run the GLM-5.3 B300x8 Modal benchmark from an installed tree
  quantuminfer quickstart      print the fastest path

The inference engine itself is Python/PyTorch/Triton and runs on NVIDIA GPUs.
This npm package is a distribution/install CLI, not a JavaScript reimplementation.`);
}
if (cmd === 'help' || cmd === '--help' || cmd === '-h') usage();
else if (cmd === 'quickstart') {
  usage();
  console.log('\nQuickstart:\n  python3 -m pip install modal torch --user\n  modal setup\n  npx quantuminfer install\n  cd quantumInfer/p27\n  modal run modal_p27.py --job t_align --gpus dev');
} else if (cmd === 'install') {
  const dest = resolve(rest[0] || 'quantumInfer');
  if (existsSync(dest) && rest[0] !== '--force') {
    console.error(`${dest} already exists; choose another directory or remove it first`);
    process.exit(1);
  }
  mkdirSync(dest, { recursive: true });
  for (const x of ['engine', 'p27', 'c27', 'data', 'results', 'vllm_plugin', 'README.md', 'LICENSE']) {
    cpSync(join(root, x), join(dest, x), { recursive: true });
  }
  console.log(`Installed quantumInfer source to ${dest}`);
  console.log('Next: python3 -m pip install modal torch --user && modal setup');
  console.log(`Then: cd ${dest}/p27 && modal run modal_p27.py --job t_align --gpus dev\nProduction vLLM path: python3 -m pip install vllm==0.34.0 ${dest}/vllm_plugin`);
} else if (cmd === 'doctor') {
  let ok = true;
  for (const x of ['python3', 'modal', 'git']) ok = sh(x, ['--version'], { stdio: 'pipe' }) && ok;
  console.log(ok ? 'doctor: required CLI tools are present' : 'doctor: missing python3, modal, or git; install with: python3 -m pip install modal --user && modal setup');
  process.exit(ok ? 0 : 1);
} else if (cmd === 'bench') {
  const dir = resolve(rest[0] || 'quantumInfer');
  const p27 = join(dir, 'p27');
  if (!existsSync(join(p27, 'modal_p27.py'))) {
    console.error(`no installed p27 tree at ${p27}; run: quantuminfer install ${dir}`);
    process.exit(1);
  }
  const arg = '{"plan":{"single":["code","chat"],"single_t1":[],"batched":[],"shared":[],"ttft":[]},"reps":2,"D":3,"C":32,"E":0,"EW":1,"W":1,"align_triton":true,"ar32":true}';
  process.exit(sh('modal', ['run', 'modal_p27.py', '--job', 'bench_glm', '--gpus', 'b300x8', '--out', 'out/res_glm.json', '--arg', arg], { cwd: p27 }) ? 0 : 1);
} else {
  console.error(`unknown command: ${cmd}`);
  usage();
  process.exit(1);
}
