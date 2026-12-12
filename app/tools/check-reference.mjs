import assert from "node:assert/strict";

let checked = 0;
function eq(actual, expected) {
  assert.deepEqual(actual, expected);
  checked++;
}

const M = 128;
const N = 128;
const K = 128;
const F = 2 * M * N * K;
const bytes = 2 * (M * K + K * N + M * N);
eq(F, 4194304);
eq(bytes, 98304);
eq(Number((F / bytes).toFixed(2)), 42.67);
eq(1.5 + Math.max(8, 12, 10), 13.5);
eq(2 * 2 * 128 * 1 * 2 * 32 * 2, 65536);
eq(Math.floor(101 / 16) * 16, 96);
eq(4 * 2 * 2 * 1, 16);
eq(3 + 5 + (4 - 1) * Math.max(3, 5), 23);
eq(Math.min(16, 32, 25), 16);

const configs = [];
for (let p = 8; p < 1024; p += 8) {
  const d = 1024 - p;
  const q = Math.min((p * 4096) / 131072, (d * 64) / 1024, 1 / (4 / 100 + 0.00001));
  configs.push({ p, d, q });
}
configs.sort((a, b) => b.q - a.q || a.p - b.p);
eq(configs[0], { p: 680, d: 344, q: 21.25 });

const emitted = [10, 14, 20];
const gaps = emitted.slice(1).map((x, i) => x - emitted[i]);
eq(gaps, [4, 6]);
eq((emitted.at(-1) - emitted[0]) / (emitted.length - 1), 5);

console.log(checked + " reference checks passed");
