import { describe, expect, it } from 'vitest';

import { benchmark, computeStats } from './benchmark';

describe('computeStats', () => {
  it('computes latency stats with R-7 percentiles', () => {
    const s = computeStats([10, 20, 30, 40]);
    expect(s.n).toBe(4);
    expect(s.meanMs).toBe(25);
    expect(s.minMs).toBe(10);
    expect(s.maxMs).toBe(40);
    expect(s.p50Ms).toBe(25);
    expect(s.p95Ms).toBeCloseTo(38.5, 12);
    expect(s.p99Ms).toBeCloseTo(39.7, 12);
    expect(s.fps).toBeCloseTo(40, 12);
  });

  it('sorts unsorted input', () => {
    const s = computeStats([40, 10, 30, 20]);
    expect(s.minMs).toBe(10);
    expect(s.maxMs).toBe(40);
    expect(s.meanMs).toBe(25);
    expect(s.p50Ms).toBe(25);
  });

  it('does not mutate the input array', () => {
    const samples = [40, 10, 30, 20];
    computeStats(samples);
    expect(samples).toEqual([40, 10, 30, 20]);
  });

  it('handles a single sample', () => {
    const s = computeStats([50]);
    expect(s.n).toBe(1);
    expect(s.meanMs).toBe(50);
    expect(s.minMs).toBe(50);
    expect(s.maxMs).toBe(50);
    expect(s.p50Ms).toBe(50);
    expect(s.p95Ms).toBe(50);
    expect(s.p99Ms).toBe(50);
    expect(s.fps).toBeCloseTo(20, 12); // 1000 / 50ms
  });

  it('handles empty input without NaN or Infinity', () => {
    const s = computeStats([]);
    expect(s).toEqual({ n: 0, meanMs: 0, minMs: 0, maxMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, fps: 0 });
  });
});

describe('benchmark', () => {
  it('times every call and returns stats', async () => {
    let calls = 0;
    const stats = await benchmark(async () => {
      await Promise.resolve();
      calls++;
    }, 5);
    expect(calls).toBe(5);
    expect(stats.n).toBe(5);
    expect(stats.meanMs).toBeGreaterThanOrEqual(0);
    expect(stats.minMs).toBeLessThanOrEqual(stats.p50Ms);
    expect(stats.p50Ms).toBeLessThanOrEqual(stats.p95Ms);
    expect(stats.p95Ms).toBeLessThanOrEqual(stats.p99Ms);
    expect(stats.p99Ms).toBeLessThanOrEqual(stats.maxMs);
    expect(Number.isFinite(stats.fps)).toBe(true);
  });

  it('runs zero times for non-positive run counts', async () => {
    let calls = 0;
    const stats = await benchmark(async () => {
      calls++;
    }, 0);
    expect(calls).toBe(0);
    expect(stats.n).toBe(0);
    expect(stats.meanMs).toBe(0);
  });

  it('awaits each call sequentially', async () => {
    const events: string[] = [];
    const stats = await benchmark(async () => {
      events.push('start');
      await new Promise((r) => setTimeout(r, 1));
      events.push('end');
    }, 2);
    expect(events).toEqual(['start', 'end', 'start', 'end']);
    expect(stats.n).toBe(2);
  });
});
