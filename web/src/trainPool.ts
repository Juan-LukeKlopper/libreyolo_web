/**
 * SharedArrayBuffer thread pool for the training kernel: the main thread runs
 * shard 0 on its own wasm instance while N workers run the other shards on
 * their instances. Partial gradients land in shared slots; the main thread
 * sums them and applies the single Adam update.
 */
import { crossOriginIsolated, sabSupported } from './device';
import { wasmUrl } from './wasm';

import type { DectWasm } from './wasm';

const IMG_ELEMS = 3 * 72 * 128;
const CELLS = 144;
const BOX_ELEMS = CELLS * 4;
const WORKER_COUNT = 3; // + main thread = 4 threads

export interface TrainBatch {
  imgs: Float64Array;
  objs: Float64Array;
  cls: Int32Array;
  box: Float64Array;
}

export interface TrainPool {
  trainStep(batch: TrainBatch, batchN: number, lr: number): Promise<number>;
  dispose(): void;
}

export function canUseTrainPool(): boolean {
  return (
    typeof Worker !== 'undefined' &&
    typeof SharedArrayBuffer !== 'undefined' &&
    sabSupported &&
    crossOriginIsolated
  );
}

interface InitMessage {
  type: 'init';
  wasmUrl: string;
  nClasses: number;
  weights: Float64Array;
  gradsOut: Float64Array;
}

interface StepMessage {
  type: 'step';
  imgs: Float64Array;
  objs: Float64Array;
  cls: Int32Array;
  box: Float64Array;
  n: number;
  denomObj: number;
  pF: number;
}

interface WorkerReply {
  type: 'ready' | 'done' | 'error';
  loss?: number;
  message?: string;
}

export async function createTrainPool(
  wasm: DectWasm,
  nClasses: number,
  weightCount: number,
): Promise<TrainPool | null> {
  if (!canUseTrainPool()) return null;
  const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;
  const workerCount = Math.min(WORKER_COUNT, Math.max(0, hw - 1));
  if (workerCount < 1) return null;

  const sab = new SharedArrayBuffer((1 + workerCount) * weightCount * 8);
  const weightsView = new Float64Array(sab, 0, weightCount);
  weightsView.set(wasm.getWeights());
  const gradsViews: Float64Array[] = [];
  for (let i = 0; i < workerCount; i++) {
    gradsViews.push(new Float64Array(sab, (1 + i) * weightCount * 8, weightCount));
  }

  const workers: Worker[] = [];
  const url = wasmUrl();
  try {
    await Promise.all(
      Array.from({ length: workerCount }, (_, i) => {
        return new Promise<void>((resolve, reject) => {
          const w = new Worker(new URL('./train-worker.ts', import.meta.url), { type: 'module' });
          workers.push(w);
          let settled = false;
          const onMessage = (ev: MessageEvent): void => {
            const msg = ev.data as WorkerReply;
            if (msg.type === 'ready') {
              settled = true;
              w.removeEventListener('message', onMessage);
              resolve();
            } else if (msg.type === 'error' && !settled) {
              settled = true;
              reject(new Error(msg.message ?? 'training worker failed'));
            }
          };
          w.addEventListener('message', onMessage);
          w.addEventListener('error', (ev) => {
            if (!settled) {
              settled = true;
              reject(new Error(ev.message || 'training worker failed to start'));
            }
          });
          const init: InitMessage = {
            type: 'init',
            wasmUrl: url,
            nClasses,
            weights: weightsView,
            gradsOut: gradsViews[i] as Float64Array,
          };
          w.postMessage(init);
        });
      }),
    );
  } catch {
    for (const w of workers) w.terminate();
    return null;
  }

  const shards = workerCount + 1;
  let disposed = false;

  const pool: TrainPool = {
    async trainStep(batch: TrainBatch, batchN: number, lr: number): Promise<number> {
      if (disposed) throw new Error('training pool has been disposed');
      let pTotal = 0;
      for (let i = 0; i < batchN * CELLS; i++) {
        if ((batch.objs[i] ?? 0) > 0.5) pTotal++;
      }
      const denomObj = batchN * CELLS;
      const pF = pTotal;

      const bounds: { start: number; end: number }[] = [];
      for (let j = 0; j < shards; j++) {
        bounds.push({
          start: Math.floor((j * batchN) / shards),
          end: Math.floor(((j + 1) * batchN) / shards),
        });
      }

      const workerJobs: Promise<number>[] = [];
      for (let i = 0; i < workerCount; i++) {
        const b = bounds[i + 1] as { start: number; end: number };
        const n = b.end - b.start;
        const w = workers[i] as Worker;
        const slot = gradsViews[i] as Float64Array;
        if (n <= 0) {
          slot.fill(0);
          workerJobs.push(Promise.resolve(0));
          continue;
        }
        const imgs = batch.imgs.slice(b.start * IMG_ELEMS, b.end * IMG_ELEMS);
        const objs = batch.objs.slice(b.start * CELLS, b.end * CELLS);
        const cls = batch.cls.slice(b.start * CELLS, b.end * CELLS);
        const box = batch.box.slice(b.start * BOX_ELEMS, b.end * BOX_ELEMS);
        const job = new Promise<number>((resolve, reject) => {
          const onMessage = (ev: MessageEvent): void => {
            const msg = ev.data as WorkerReply;
            if (msg.type === 'done') {
              w.removeEventListener('message', onMessage);
              resolve(msg.loss ?? 0);
            } else if (msg.type === 'error') {
              w.removeEventListener('message', onMessage);
              reject(new Error(msg.message ?? 'training worker step failed'));
            }
          };
          w.addEventListener('message', onMessage);
          const step: StepMessage = { type: 'step', imgs, objs, cls, box, n, denomObj, pF };
          w.postMessage(step, [imgs.buffer, objs.buffer, cls.buffer, box.buffer]);
        });
        workerJobs.push(job);
      }

      // Main thread shard 0, overlapping with the workers.
      const mainBounds = bounds[0] as { start: number; end: number };
      const mainN = mainBounds.end - mainBounds.start;
      let mainLoss = 0;
      let grads: Float64Array;
      if (mainN > 0) {
        const imgs = batch.imgs.subarray(
          mainBounds.start * IMG_ELEMS,
          mainBounds.end * IMG_ELEMS,
        );
        const objs = batch.objs.subarray(mainBounds.start * CELLS, mainBounds.end * CELLS);
        const cls = batch.cls.subarray(mainBounds.start * CELLS, mainBounds.end * CELLS);
        const box = batch.box.subarray(mainBounds.start * BOX_ELEMS, mainBounds.end * BOX_ELEMS);
        mainLoss = wasm.gradAccum(imgs, objs, cls, box, mainN, denomObj, pF);
        grads = wasm.getGrads();
      } else {
        grads = new Float64Array(weightCount);
      }

      const workerLosses = await Promise.all(workerJobs);
      let totalLoss = mainLoss;
      for (const l of workerLosses) totalLoss += l;
      for (let i = 0; i < workerCount; i++) {
        const slot = gradsViews[i] as Float64Array;
        for (let k = 0; k < weightCount; k++) {
          grads[k] = (grads[k] ?? 0) + (slot[k] ?? 0);
        }
      }

      wasm.applyGrads(grads, lr);
      weightsView.set(wasm.getWeights());
      return totalLoss;
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      for (const w of workers) {
        try {
          w.postMessage({ type: 'dispose' });
        } catch {
          // worker already gone
        }
        w.terminate();
      }
    },
  };

  return pool;
}
