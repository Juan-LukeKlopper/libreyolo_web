import type { LatencyStats } from './types';

/** R-7 linear-interpolated percentile over an ascending-sorted array. */
function quantile(sorted: number[], p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const rank = p * (n - 1);
  const lower = Math.floor(rank);
  const upper = Math.ceil(rank);
  const lowerValue = sorted[lower] ?? 0;
  const upperValue = sorted[upper] ?? lowerValue;
  return lowerValue + (upperValue - lowerValue) * (rank - lower);
}

export function computeStats(samplesMs: number[]): LatencyStats {
  const sorted = [...samplesMs].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) {
    return { n: 0, meanMs: 0, minMs: 0, maxMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, fps: 0 };
  }
  let sum = 0;
  for (const v of sorted) sum += v;
  const mean = sum / n;
  return {
    n,
    meanMs: mean,
    minMs: sorted[0] ?? 0,
    maxMs: sorted[n - 1] ?? 0,
    p50Ms: quantile(sorted, 0.5),
    p95Ms: quantile(sorted, 0.95),
    p99Ms: quantile(sorted, 0.99),
    fps: mean > 0 ? 1000 / mean : 0,
  };
}

export async function benchmark(fn: () => Promise<unknown>, runs: number): Promise<LatencyStats> {
  const count = Number.isFinite(runs) ? Math.max(0, Math.floor(runs)) : 0;
  const times: number[] = [];
  for (let i = 0; i < count; i++) {
    const t0 = performance.now();
    await fn();
    times.push(performance.now() - t0);
  }
  return computeStats(times);
}
