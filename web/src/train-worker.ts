/**
 * Training worker: runs the Rust/WASM kernel on one shard of a batch.
 * Weights and the partial-gradient output live in SharedArrayBuffer views
 * owned by the main thread (trainPool.ts).
 */
import { loadWasm } from './wasm';

import type { DectWasm } from './wasm';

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

interface DisposeMessage {
  type: 'dispose';
}

type WorkerMessage = InitMessage | StepMessage | DisposeMessage;

const scope = self as unknown as {
  onmessage: ((e: MessageEvent) => void) | null;
  postMessage: (msg: unknown) => void;
  close: () => void;
};

let wasm: DectWasm | null = null;
let weightsView: Float64Array | null = null;
let gradsOut: Float64Array | null = null;
let chain: Promise<void> = Promise.resolve();

async function handleInit(msg: InitMessage): Promise<void> {
  const loaded = await loadWasm(msg.wasmUrl);
  loaded.init(0, msg.nClasses);
  wasm = loaded;
  weightsView = msg.weights;
  gradsOut = msg.gradsOut;
  scope.postMessage({ type: 'ready' });
}

function handleStep(msg: StepMessage): void {
  const w = wasm;
  const wv = weightsView;
  const out = gradsOut;
  if (!w || !wv || !out) throw new Error('worker not initialised');
  w.setWeights(wv);
  const loss = w.gradAccum(msg.imgs, msg.objs, msg.cls, msg.box, msg.n, msg.denomObj, msg.pF);
  const grads = w.getGrads();
  out.set(grads);
  scope.postMessage({ type: 'done', loss });
}

scope.onmessage = (e: MessageEvent) => {
  const msg = e.data as WorkerMessage;
  chain = chain.then(async () => {
    try {
      if (msg.type === 'init') {
        await handleInit(msg);
      } else if (msg.type === 'step') {
        handleStep(msg);
      } else if (msg.type === 'dispose') {
        scope.close();
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      scope.postMessage({ type: 'error', message });
    }
  });
};
