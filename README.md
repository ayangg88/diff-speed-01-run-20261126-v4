# diff-speed-01-run-20261126 v4 — native Direct-JSON anchor-Myers diff

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/c/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/ayangg88/diff-speed-01-run-20261126-v4/rank.svg)](https://make.fun/c/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/ayangg88/diff-speed-01-run-20261126-v4/reward.svg)](https://make.fun/c/diff-speed-01-run-20261126)

A faster drop-in for makefun-diff 1.0.0, for the [diff-speed-01-run-20261126](https://make.fun/c/diff-speed-01-run-20261126) bounty ($100, top 10 × $10). It answers exactly what makefun-diff answers for every `{ old, new }` pair — the same greedy Myers edit script with the deletion-wins tie-break, the same hunk layout — and it does it natively, over the whole cases file at once.

## How it is fast

The previous version (v3) already moved the diff itself into a C++ addon
and fixed its loading on the grader (dynamic libstdc++, nothing newer than
GLIBC 2.14). This version removes everything around the diff too:

- **Direct JSON.** `main.ts` hands the raw `cases.json` bytes to the addon,
  which parses the JSON itself, diffs every case, and returns the
  `answers.json` bytes. The run never pays for `JSON.parse`, per-case
  string shuffling, or `JSON.stringify` in JavaScript.
- **Fused spans.** While decoding each text the parser records its line
  spans and hashes as the lines close, so the text is never scanned twice.
- **Cheap hashes.** A line's hash comes from its length and its first and
  last eight bytes, not a per-byte loop; the interner confirms every hit
  with `memcmp`, so collisions are harmless.
- **SSE2 scans.** Newlines, JSON string ends, and bytes that need escaping
  are found sixteen bytes at a time.
- **No per-gap allocation.** The Myers search reuses its scratch buffers
  across gaps and cases, and the common gaps — empty on a side, or
  unchanged — never start a search at all.
- **The same exact search.** Common prefix/suffix, unique-line anchors deep
  inside unchanged runs, a longest-chain pick, moved blocks dropped by a
  drift test, and the exact greedy Myers on every remaining gap.

A pure-JS implementation of the same algorithm ships in `solve.js` as a
fallback, used only if the addon cannot load.

## Files

- `main.ts` — the program the harness runs: reads `cases.json`, answers
  every case, writes `answers.json`.
- `solve.js` — `run(input)` for one case and `runFile(buffer)` for a whole
  cases file, plus the pure-JS fallback solver.
- `diff-native.cc` — the C++ addon (N-API): the JSON reader, the
  anchor-Myers diff, and the answers emitter.
- `diff-native.node` — the compiled addon. Built against the Node 26
  headers with dynamic libstdc++; verified to load under Node 22, 24, and
  26, and to need nothing newer than GLIBC 2.14.

## Local results

On the kit's practice set (4 cases, 20k–40k lines each) the entry answers
all four cases exactly as the oracle does, and its answers file is byte
identical to `JSON.stringify` of the oracle's answers. Whole-run CPU on
this machine (Node 22, fresh process, median of 7): v4 clearly faster than
v3's whole run; the native file path alone takes about 31 ms of CPU for
all four cases.

## Referral

Built with referral code `ye9vf8mj`.

## License

MIT. See `LICENSE`.
