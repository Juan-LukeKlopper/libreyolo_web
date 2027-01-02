/** A single annotation box in image pixel coordinates. */
export interface Box {
  cls: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DatasetImage {
  id: string;
  name: string;
  file: string;
  w: number;
  h: number;
  boxes: Box[];
}

export type ModelKind = 'libreyolo-head' | 'ssdlite-head' | 'dect-nano';

export interface ModelSummary {
  kind?: ModelKind;
  run_id?: string;
  classes: string[];
  n_classes: number;
  epochs: number;
  seed: number;
  lr: number;
  batch: number;
  weight_count: number;
  created: string;
  loss: number[];
  val_loss: number[];
}

export interface ModelFile extends ModelSummary {
  weights_b64: string;
}

/** One persisted training run: hyperparameters, curves and the model it produced. */
export interface RunRecord {
  id: string;
  kind: ModelKind;
  created: string;
  classes: string[];
  epochs: number;
  lr: number;
  batch: number;
  seed: number;
  loss: number[];
  val_loss: number[];
  best_epoch: number;
  best_metric: 'val_loss' | 'loss';
  best_value: number;
  model: ModelFile;
}

export interface AppState {
  classes: string[];
  images: DatasetImage[];
  model: ModelSummary | null;
}

/** A decoded custom-model detection in image pixel coordinates. */
export interface Detection {
  cls: number;
  conf: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** A decoded base-model detection: box is normalized [ymin, xmin, ymax, xmax]. */
export interface BaseDetection {
  score: number;
  classId: number;
  label: string;
  box: [number, number, number, number];
}

export interface LatencyStats {
  n: number;
  meanMs: number;
  minMs: number;
  maxMs: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
  fps: number;
}

export interface DeviceInfo {
  schema: string;
  timestamp: string;
  userAgent: string;
  browser: string;
  os: string;
  platform: string;
  language: string;
  hardwareConcurrency: number;
  deviceMemoryGB: number | null;
  crossOriginIsolated: boolean;
  sharedArrayBuffer: boolean;
  wasmSimdSupported: boolean;
  wasmThreadsSupported: boolean;
  screen: string;
  viewport: string;
  pixelRatio: number;
  timezone: string;
  ortVersion: string;
}
