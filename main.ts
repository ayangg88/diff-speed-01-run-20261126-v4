// main.ts — the program the harness runs: node /bot/main.ts (node 22).
// It reads every case from /input/cases.json, answers each one, and writes
// the answers in order to /output/answers.json. Outside a container,
// MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR stand in for /input and /output.
//
// The fast path hands the raw file bytes to the native addon, which parses
// the JSON, diffs every case, and returns the answers file's bytes — so the
// run never pays for JSON.parse, per-case string shuffling, or
// JSON.stringify. If the addon is missing or refuses the file, the driver
// falls back to the plain shape: parse the JSON, answer each case with
// run(), and stringify the answers.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

// Keep V8's incremental marking off for the whole run; set before solve.js
// is imported so all of its work runs under it.
setFlagsFromString('--no-incremental-marking');

type Solver = {
  run: (input: unknown) => unknown;
  runFile?: (buf: Buffer) => Buffer;
};
const solver = (await import(new URL('./solve.js', import.meta.url).href)) as Solver;

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const raw = readFileSync(join(inputDir, 'cases.json'));
let answers: Buffer | null = null;
if (typeof solver.runFile === 'function') {
  try {
    answers = solver.runFile(raw);
  } catch {
    answers = null;
  }
}
if (answers === null) {
  const cases = JSON.parse(raw.toString('utf8')) as {
    id: string;
    input: unknown;
  }[];
  const out = cases.map((c) => solver.run(c.input));
  answers = Buffer.from(JSON.stringify(out), 'utf8');
}

mkdirSync(outputDir, { recursive: true });
writeFileSync(join(outputDir, 'answers.json'), answers);
