import { openEditor } from './annotate';
import {
  BASE,
  addSample,
  deleteModel,
  fileUrl,
  getDatasets,
  getModel,
  getRuns,
  getSamples,
  getState,
  holdoutUrl,
  initStorage,
  loadSampleDataset,
  putDataset,
  putRuns,
  saveModel,
  uploadImage,
} from './api';
import { benchmark } from './benchmark';
import { classChipColors, drawBaseDetections, drawBoxes } from './detection';
import { crossOriginIsolated, sabSupported, simdSupported } from './device';
import { boxFeatures, classifyProposals, dedupeProposals, trainHead } from './head';
import { classNamesFromText, parseCocoJson, parseDectJson, parseYoloLabels } from './import';
import { imageToRgb, loadImageFromFile, loadImageFromUrl } from './image';
import { buildDectOnnx } from './onnx';
import { buildExportFile } from './export';
import { createBaseRunner, createCustomRunner, detectCustom } from './ort';
import { splitTrainVal, trainModel } from './train';
import { decodeWeightsB64, encodeWeightsB64 } from './wasm';
import { createYoloRunner } from './yolo';
import './styles.css';

import type { EditorHandle } from './annotate';
import type { ExportFormat, ExportModel } from './export';
import type { BaseRunner, CustomRunner } from './ort';
import type { HeadSample } from './head';
import type { YoloLabelFile } from './import';
import type { Proposal } from './head';
import type { TrainParams, TrainProgress, TrainResult } from './train';
import type { YoloRunner } from './yolo';
import type {
  AppState,
  BaseDetection,
  Box,
  DatasetImage,
  Detection,
  LatencyStats,
  ModelFile,
  ModelKind,
  ModelSummary,
  RunRecord,
} from './types';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
type TabName = 'detect' | 'dataset' | 'train';
type DetectMode = 'custom' | 'base-yolo' | 'base-ssdlite';
type DetectSource =
  | { kind: 'file'; file: File }
  | { kind: 'sample'; name: string }
  | { kind: 'dataset'; id: string }
  | null;

interface SampleItem {
  name: string;
  group: string;
  url: string;
}

type ModelPayload = ModelFile & { split: TrainResult['split'] };

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------
function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing element #${id}`);
  return el as T;
}

function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className !== undefined) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fmtNum(v: number): string {
  if (!Number.isFinite(v)) return 'n/a';
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function fmtLoss(v: number): string {
  return Number.isFinite(v) ? v.toFixed(4) : 'n/a';
}

function formatAxis(v: number): string {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

function applyChipColor(chip: HTMLElement, cls: number): void {
  const { bg, fg } = classChipColors(cls);
  chip.style.setProperty('--chip-color', bg);
  chip.style.color = fg;
}

function resolveSampleUrl(raw: string): string {
  if (/^(https?:|blob:|data:)/i.test(raw)) return raw;
  if (raw.startsWith(BASE)) return raw;
  return BASE + raw.replace(/^\/+/, '');
}

// ---------------------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------------------
const bannerEl = byId<HTMLDivElement>('banner');

const coiBadge = byId<HTMLSpanElement>('coi-badge');
const simdBadge = byId<HTMLSpanElement>('simd-badge');
const modelBadge = byId<HTMLSpanElement>('model-badge');
const tabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('button.tab[data-tab]'));
const views: Record<TabName, HTMLElement> = {
  detect: byId<HTMLElement>('view-detect'),
  dataset: byId<HTMLElement>('view-dataset'),
  train: byId<HTMLElement>('view-train'),
};

// Detect
const detectModeSelect = byId<HTMLSelectElement>('detect-mode');
const detectConfInput = byId<HTMLInputElement>('detect-conf');
const detectConfValue = byId<HTMLSpanElement>('detect-conf-value');
const detectRunBtn = byId<HTMLButtonElement>('detect-run');
const detectStatus = byId<HTMLSpanElement>('detect-status');
const detectNoModel = byId<HTMLParagraphElement>('detect-no-model');
const detectDropzone = byId<HTMLDivElement>('detect-dropzone');
const detectFileInput = byId<HTMLInputElement>('detect-file');
const detectDatasetThumbs = byId<HTMLDivElement>('detect-dataset-thumbs');
const detectDatasetEmpty = byId<HTMLParagraphElement>('detect-dataset-empty');
const detectSampleSelect = byId<HTMLSelectElement>('detect-sample-select');
const detectSamplesGrid = byId<HTMLDivElement>('detect-samples-grid');
const detectPickBtn = byId<HTMLButtonElement>('detect-pick');
const detectSourcePanel = byId<HTMLElement>('detect-source');
const detectSourceClose = byId<HTMLButtonElement>('detect-source-close');
const detectCanvas = byId<HTMLCanvasElement>('detect-canvas');
const detectEmpty = byId<HTMLDivElement>('detect-empty');
const detectPreviewCopy = byId<HTMLParagraphElement>('detect-preview-copy');
const detectEditBtn = byId<HTMLButtonElement>('detect-edit');
const detectLatency = byId<HTMLParagraphElement>('detect-latency');
const detectResultsBody = byId<HTMLTableSectionElement>('detect-results-body');
const detectResultsEmpty = byId<HTMLParagraphElement>('detect-results-empty');
const detectBenchBtn = byId<HTMLButtonElement>('detect-benchmark');
const detectBenchResult = byId<HTMLSpanElement>('detect-bench-result');
const detectEmptySampleBtn = byId<HTMLButtonElement>('detect-empty-sample');
const detectCompareBtn = byId<HTMLButtonElement>('detect-compare');
const comparePanel = byId<HTMLElement>('detect-compare-panel');
const compareBaseCanvas = byId<HTMLCanvasElement>('compare-base');
const compareCustomCanvas = byId<HTMLCanvasElement>('compare-custom');
const compareBaseCap = byId<HTMLElement>('compare-base-cap');
const compareCustomCap = byId<HTMLElement>('compare-custom-cap');
const compareNote = byId<HTMLElement>('compare-note');

// Dataset
const classChipsEl = byId<HTMLDivElement>('class-chips');
const classEmpty = byId<HTMLParagraphElement>('class-empty');
const classAddInput = byId<HTMLInputElement>('class-add-input');
const classAddBtn = byId<HTMLButtonElement>('class-add-btn');
const datasetSaveStatus = byId<HTMLSpanElement>('dataset-save-status');
const datasetSummary = byId<HTMLParagraphElement>('dataset-summary');
const datasetAddFiles = byId<HTMLInputElement>('dataset-add-files');
const datasetSamplesToggle = byId<HTMLButtonElement>('dataset-samples-toggle');
const datasetSamplesPanel = byId<HTMLDivElement>('dataset-samples-panel');
const datasetSamplesGrid = byId<HTMLDivElement>('dataset-samples-grid');
const datasetSamplesEmpty = byId<HTMLParagraphElement>('dataset-samples-empty');
const datasetSamplesClose = byId<HTMLButtonElement>('dataset-samples-close');
const datasetStatus = byId<HTMLParagraphElement>('dataset-status');
const datasetGrid = byId<HTMLDivElement>('dataset-grid');
const datasetGridEmpty = byId<HTMLParagraphElement>('dataset-grid-empty');
const datasetExportBtn = byId<HTMLButtonElement>('dataset-export-btn');
const datasetImagesPanel = byId<HTMLDivElement>('dataset-images-panel');
const datasetEditor = byId<HTMLDivElement>('dataset-editor');
const editorTitle = byId<HTMLHeadingElement>('editor-title');
const editorBackBtn = byId<HTMLButtonElement>('editor-back');
const editorClassSelect = byId<HTMLSelectElement>('editor-class-select');
const editorDeleteBtn = byId<HTMLButtonElement>('editor-delete-box');
const editorCoords = byId<HTMLSpanElement>('editor-coords');
const editorSaveStatus = byId<HTMLSpanElement>('editor-save-status');
const editorCanvas = byId<HTMLCanvasElement>('editor-canvas');
const editorBoxList = byId<HTMLDivElement>('editor-box-list');
const datasetLoadSampleBtn = byId<HTMLButtonElement>('dataset-load-sample');
const datasetImportZone = byId<HTMLDivElement>('dataset-import-zone');
const datasetImportFiles = byId<HTMLInputElement>('dataset-import-files');
const datasetImportStatus = byId<HTMLParagraphElement>('dataset-import-status');
const datasetNextTrainBtn = byId<HTMLButtonElement>('dataset-next-train');
const datasetNextCopy = byId<HTMLParagraphElement>('dataset-next-copy');

// Train
const trainStatImages = byId<HTMLDivElement>('train-stat-images');
const trainStatBoxes = byId<HTMLDivElement>('train-stat-boxes');
const trainStatClasses = byId<HTMLDivElement>('train-stat-classes');
const trainStatTrain = byId<HTMLDivElement>('train-stat-train');
const trainStatVal = byId<HTMLDivElement>('train-stat-val');
const trainValIds = byId<HTMLDivElement>('train-val-ids');
const trainEpochsInput = byId<HTMLInputElement>('train-epochs');
const trainLrInput = byId<HTMLInputElement>('train-lr');
const trainBatchInput = byId<HTMLInputElement>('train-batch');
const trainSeedInput = byId<HTMLInputElement>('train-seed');
const trainParamError = byId<HTMLParagraphElement>('train-param-error');
const trainStartBtn = byId<HTMLButtonElement>('train-start');
const trainCancelBtn = byId<HTMLButtonElement>('train-cancel');
const trainDeleteModelBtn = byId<HTMLButtonElement>('train-delete-model');
const trainStatusEl = byId<HTMLSpanElement>('train-status');
const trainHint = byId<HTMLParagraphElement>('train-hint');
const trainProgressWrap = byId<HTMLDivElement>('train-progress-wrap');
const trainProgress = byId<HTMLDivElement>('train-progress');
const trainProgressBar = byId<HTMLDivElement>('train-progress-bar');
const trainProgressText = byId<HTMLSpanElement>('train-progress-text');
const trainElapsed = byId<HTMLSpanElement>('train-elapsed');
const trainChart = byId<HTMLCanvasElement>('train-chart');
const trainLog = byId<HTMLDivElement>('train-log');
const trainError = byId<HTMLParagraphElement>('train-error');
const trainSuccess = byId<HTMLDivElement>('train-success');
const trainSuccessText = byId<HTMLParagraphElement>('train-success-text');
const trainOpenDetectBtn = byId<HTMLButtonElement>('train-open-detect');
const trainDownloadBundleBtn = byId<HTMLButtonElement>('train-download-bundle');
const trainExportCard = byId<HTMLElement>('train-export-card');
const trainExportFormat = byId<HTMLSelectElement>('train-export-format');
const trainExportBtn = byId<HTMLButtonElement>('train-export-btn');
const trainExportNote = byId<HTMLParagraphElement>('train-export-note');
const trainExportStatus = byId<HTMLSpanElement>('train-export-status');
const trainLoadSampleBtn = byId<HTMLButtonElement>('train-load-sample');
const trainCompareBtn = byId<HTMLButtonElement>('train-compare');
const trainModelDect = byId<HTMLInputElement>('train-model-dect');
const trainModelSsdlite = byId<HTMLInputElement>('train-model-ssdlite');
const trainModelNote = byId<HTMLParagraphElement>('train-model-note');
const chartShowHistoryInput = byId<HTMLInputElement>('chart-show-history');
const chartReadout = byId<HTMLParagraphElement>('chart-readout');
const runCountEl = byId<HTMLSpanElement>('run-count');
const runEmptyEl = byId<HTMLParagraphElement>('run-empty');
const runListEl = byId<HTMLUListElement>('run-list');
const runDetailEl = byId<HTMLDivElement>('run-detail');
const runSummaryBody = byId<HTMLTableSectionElement>('run-summary-body');
const runPointsBody = byId<HTMLTableSectionElement>('run-points-body');

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------
let state: AppState = { classes: [], images: [], model: null };
let activeTab: TabName = 'detect';

// Tabs / banners
function showBanner(msg: string, kind: 'error' | 'info' = 'error'): void {
  bannerEl.textContent = msg;
  bannerEl.className = `banner ${kind}`;
  bannerEl.hidden = false;
}

function showTab(name: TabName): void {
  activeTab = name;
  for (const btn of tabButtons) {
    const tab = btn.dataset['tab'];
    const active = tab === name;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
    btn.tabIndex = active ? 0 : -1;
  }
  views.detect.hidden = name !== 'detect';
  views.dataset.hidden = name !== 'dataset';
  views.train.hidden = name !== 'train';
  if (name === 'train') renderTrainStats();
  if (name === 'detect') syncDetectButtons();
}

// ---------------------------------------------------------------------------
// Device + model badges
// ---------------------------------------------------------------------------
function renderDeviceBadges(): void {
  coiBadge.textContent = `COI: ${crossOriginIsolated ? 'enabled' : 'disabled'}`;
  coiBadge.className = `badge ${crossOriginIsolated ? 'ok' : 'warn'}`;
  coiBadge.title = `SharedArrayBuffer: ${sabSupported ? 'available' : 'unavailable'}`;

  simdBadge.textContent = `SIMD: ${simdSupported ? 'supported' : 'unsupported'}`;
  simdBadge.className = `badge ${simdSupported ? 'ok' : 'warn'}`;
}

function renderModelBadge(): void {
  const model = state.model;
  if (model) {
    const n = typeof model.n_classes === 'number' ? model.n_classes : model.classes.length;
    const kindLabel = modelKind(model) === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano';
    modelBadge.textContent = `Custom model: ${n} classes · ${model.epochs} epochs · ${kindLabel}`;
    modelBadge.className = 'badge ok';
    modelBadge.title = `created ${model.created} · seed ${model.seed} · lr ${model.lr} · batch ${model.batch} · weights ${model.weight_count}`;
  } else {
    modelBadge.textContent = 'no custom model yet';
    modelBadge.className = 'badge';
    modelBadge.title = '';
  }
  detectNoModel.hidden = model !== null;
}

// ---------------------------------------------------------------------------
// Dataset persistence (debounced PUT /api/dataset)
// ---------------------------------------------------------------------------
let saveTimer: number | null = null;
let saveChain: Promise<void> = Promise.resolve();
let datasetRevision = 0;
let savedRevision = 0;

function updateSaveStatusText(text: string, stateName: 'ok' | 'saving' | 'danger'): void {
  datasetSaveStatus.textContent = text;
  datasetSaveStatus.dataset['state'] = stateName;
  editorSaveStatus.textContent = text;
  editorSaveStatus.dataset['state'] = stateName;
}

function cloneDataset(
  images: DatasetImage[],
  classes: string[],
): {
  classes: string[];
  images: DatasetImage[];
} {
  return {
    classes: [...classes],
    images: images.map((im) => ({
      id: im.id,
      name: im.name,
      file: im.file,
      w: im.w,
      h: im.h,
      boxes: im.boxes.map((b) => ({ cls: b.cls, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 })),
    })),
  };
}

function markDatasetChanged(immediate = false): void {
  datasetRevision++;
  updateSaveStatusText('saving…', 'saving');
  if (saveTimer !== null) {
    window.clearTimeout(saveTimer);
    saveTimer = null;
  }
  if (immediate) {
    void flushDatasetSave();
    return;
  }
  saveTimer = window.setTimeout(() => {
    saveTimer = null;
    void flushDatasetSave();
  }, 400);
}

function flushDatasetSave(): Promise<void> {
  if (saveTimer !== null) {
    window.clearTimeout(saveTimer);
    saveTimer = null;
  }
  const rev = datasetRevision;
  const { classes, images } = cloneDataset(state.images, state.classes);
  const task = async (): Promise<void> => {
    try {
      await putDataset(classes, images);
      savedRevision = Math.max(savedRevision, rev);
      if (savedRevision >= datasetRevision) updateSaveStatusText('saved', 'ok');
      else updateSaveStatusText('saving…', 'saving');
    } catch (e) {
      const msg = errorMessage(e);
      updateSaveStatusText(`save failed: ${msg}`, 'danger');
      showBanner(`Dataset save failed: ${msg}`);
    }
  };
  saveChain = saveChain.then(task, task);
  return saveChain;
}

// ---------------------------------------------------------------------------
// Dataset views (classes, summary, card grid, detect thumbnails, train stats)
// ---------------------------------------------------------------------------
function totalBoxes(): number {
  let n = 0;
  for (const im of state.images) n += im.boxes.length;
  return n;
}

function classBoxCount(clsIndex: number): number {
  let n = 0;
  for (const im of state.images) {
    for (const b of im.boxes) if (b.cls === clsIndex) n++;
  }
  return n;
}

function renderClassChips(): void {
  classChipsEl.replaceChildren();
  classEmpty.hidden = state.classes.length > 0;
  state.classes.forEach((name, idx) => {
    const chip = el('span', 'class-chip editable');
    applyChipColor(chip, idx);
    const label = el('span', 'chip-label', name);
    const count = el('span', 'chip-count', String(classBoxCount(idx)));
    const del = el('button', 'chip-del', '×');
    del.type = 'button';
    del.title = `Delete class ${name}`;
    del.setAttribute('aria-label', `Delete class ${name}`);
    del.addEventListener('click', () => handleDeleteClass(idx));
    chip.append(label, count, del);
    classChipsEl.append(chip);
  });
}

function renderDatasetSummary(): void {
  datasetSummary.textContent = `${plural(state.images.length, 'image')} · ${plural(totalBoxes(), 'box', 'boxes')}`;
}

function renderDatasetGrid(): void {
  datasetGrid.replaceChildren();
  datasetGridEmpty.hidden = state.images.length > 0;

  for (const image of state.images) {
    const card = el('article', 'image-card');

    const thumbWrap = el('div', 'image-thumb-wrap');
    const thumb = el('img', 'image-thumb');
    thumb.src = fileUrl(`state/${image.file}`);
    thumb.alt = image.name;
    thumb.loading = 'lazy';
    thumbWrap.append(thumb);

    const body = el('div', 'image-card-body');
    const nameEl = el('h3', 'image-name', image.name);
    nameEl.title = `${image.name} · ${image.w}×${image.h}`;
    const meta = el(
      'p',
      'image-meta mono',
      `${plural(image.boxes.length, 'box', 'boxes')} · ${image.w}×${image.h}`,
    );

    const chipRow = el('div', 'chip-row');
    const used = new Set<number>();
    for (const b of image.boxes) used.add(b.cls);
    if (used.size === 0) {
      chipRow.append(el('span', 'muted small', 'no boxes'));
    } else {
      for (const clsIdx of Array.from(used).sort((a, b) => a - b)) {
        const chip = el('span', 'class-chip', state.classes[clsIdx] ?? `class ${clsIdx}`);
        applyChipColor(chip, clsIdx);
        chipRow.append(chip);
      }
    }

    const actions = el('div', 'action-row image-actions');
    const editBtn = el('button', 'secondary small-btn', 'Edit');
    editBtn.type = 'button';
    editBtn.addEventListener('click', () => void openEditorForImage(image.id));
    const delBtn = el('button', 'danger small-btn', 'Delete');
    delBtn.type = 'button';
    delBtn.addEventListener('click', () => handleDeleteImage(image.id));
    actions.append(editBtn, delBtn);

    body.append(nameEl, meta, chipRow, actions);
    card.append(thumbWrap, body);
    datasetGrid.append(card);
  }
}

function renderDetectDatasetThumbs(): void {
  detectDatasetThumbs.replaceChildren();
  detectDatasetEmpty.hidden = state.images.length > 0;
  for (const image of state.images) {
    const btn = el('button', 'detect-thumb');
    btn.type = 'button';
    btn.title = `${image.name} (${image.w}×${image.h})`;
    btn.setAttribute('aria-label', `Load dataset image ${image.name}`);
    const img = el('img');
    img.src = fileUrl(`state/${image.file}`);
    img.alt = image.name;
    img.loading = 'lazy';
    btn.append(img);
    btn.addEventListener('click', () => void loadDetectFromDataset(image));
    detectDatasetThumbs.append(btn);
  }
}

function renderTrainStats(): void {
  const images = state.images;
  const boxes = totalBoxes();
  trainStatImages.textContent = String(images.length);
  trainStatBoxes.textContent = String(boxes);
  trainStatClasses.textContent = String(state.classes.length);

  let split: { train: DatasetImage[]; val: DatasetImage[] } = { train: [], val: [] };
  try {
    split = splitTrainVal(images);
  } catch {
    // splitTrainVal should never fail; keep zeroed stats as a fallback.
  }
  trainStatTrain.textContent = String(split.train.length);
  trainStatVal.textContent = String(split.val.length);

  trainValIds.replaceChildren();
  if (split.val.length === 0) {
    trainValIds.append(el('span', 'muted', 'none'));
  } else {
    for (const im of split.val) {
      trainValIds.append(el('span', 'val-id mono', `${im.id} (${im.name})`));
    }
  }
  updateTrainControls();
}

function renderHandoff(): void {
  const ready = state.images.length > 0 && totalBoxes() > 0 && state.classes.length > 0;
  datasetNextTrainBtn.disabled = !ready || trainRunning;
  if (ready) {
    datasetNextCopy.textContent = `${plural(state.images.length, 'image')} · ${plural(totalBoxes(), 'box', 'boxes')} · ${plural(state.classes.length, 'class', 'classes')} ready to train`;
  } else if (state.images.length === 0) {
    datasetNextCopy.textContent = 'Add photos or load the sample dataset first';
  } else if (totalBoxes() === 0) {
    datasetNextCopy.textContent = 'Annotate at least one box in the editor';
  } else {
    datasetNextCopy.textContent = 'Add at least one class';
  }
}

function refreshDatasetViews(): void {
  renderClassChips();
  renderDatasetSummary();
  renderDatasetGrid();
  renderDetectDatasetThumbs();
  renderTrainStats();
  renderHandoff();
}

// ---------------------------------------------------------------------------
// Class manager
// ---------------------------------------------------------------------------
function populateEditorClassSelect(): void {
  const prev = editorClassSelect.value;
  editorClassSelect.replaceChildren();
  if (state.classes.length === 0) {
    const opt = el('option', undefined, 'no classes, add one above');
    opt.value = '';
    opt.disabled = true;
    editorClassSelect.append(opt);
    editorClassSelect.disabled = true;
    return;
  }
  editorClassSelect.disabled = false;
  state.classes.forEach((name, idx) => {
    const opt = el('option', undefined, `${idx}: ${name}`);
    opt.value = String(idx);
    editorClassSelect.append(opt);
  });
  const prevNum = Number(prev);
  const keep =
    Number.isInteger(prevNum) && prevNum >= 0 && prevNum < state.classes.length
      ? String(prevNum)
      : '0';
  editorClassSelect.value = keep;
  editorHandle?.setActiveClass(Number(keep));
}

function handleAddClass(): void {
  const name = classAddInput.value.trim();
  if (!name) {
    classAddInput.focus();
    return;
  }
  if (state.classes.length >= 64) {
    showBanner('dect-nano supports at most 64 classes.');
    return;
  }
  if (state.classes.includes(name)) {
    showBanner(`Class "${name}" already exists.`);
    return;
  }
  state.classes.push(name);
  classAddInput.value = '';
  renderClassChips();
  renderDatasetSummary();
  renderDatasetGrid();
  renderTrainStats();
  if (editorHandle) {
    editorHandle.setClasses(state.classes);
    populateEditorClassSelect();
  }
  markDatasetChanged();
}

function handleDeleteClass(index: number): void {
  const name = state.classes[index];
  if (name === undefined) return;
  const used = classBoxCount(index);
  if (used > 0) {
    const ok = window.confirm(
      `Class "${name}" is used by ${plural(used, 'box', 'boxes')}. Delete the class and those boxes?`,
    );
    if (!ok) return;
  }
  state.classes.splice(index, 1);
  for (const im of state.images) {
    const nextBoxes: Box[] = [];
    for (const b of im.boxes) {
      if (b.cls === index) continue;
      nextBoxes.push(b.cls > index ? { ...b, cls: b.cls - 1 } : b);
    }
    im.boxes = nextBoxes;
  }

  renderClassChips();
  renderDatasetSummary();
  renderDatasetGrid();
  renderTrainStats();

  if (editorHandle) {
    editorHandle.setClasses(state.classes);
    if (editingImageId !== null) {
      const target = state.images.find((i) => i.id === editingImageId);
      if (target) editorHandle.setBoxes(target.boxes);
    }
    populateEditorClassSelect();
  }
  markDatasetChanged();
}

// ---------------------------------------------------------------------------
// Dataset image actions
// ---------------------------------------------------------------------------
function handleDeleteImage(id: string): void {
  const idx = state.images.findIndex((i) => i.id === id);
  if (idx < 0) return;
  const removed = state.images.splice(idx, 1)[0];
  if (editingImageId === id) closeEditor();
  refreshDatasetViews();
  markDatasetChanged();
  datasetStatus.textContent = `Removed ${removed?.name ?? id}`;
}

async function addImageFiles(files: File[], statusEl: HTMLElement): Promise<void> {
  let added = 0;
  const errors: string[] = [];
  for (const file of files) {
    statusEl.textContent = `Uploading ${file.name}…`;
    try {
      const img = await loadImageFromFile(file);
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      if (!w || !h) throw new Error('could not determine image dimensions');
      const entry = await uploadImage(file, w, h);
      state.images.push(entry);
      added++;
      refreshDatasetViews();
      markDatasetChanged();
    } catch (e) {
      errors.push(`${file.name}: ${errorMessage(e)}`);
    }
  }
  if (added > 0) {
    statusEl.textContent = `Added ${plural(added, 'image')}${errors.length ? ` · ${errors.length} failed` : ''}`;
  } else {
    statusEl.textContent = errors[0] ?? 'No images added.';
  }
  if (errors.length > 0) showBanner(`Image upload failed:\n${errors.join('\n')}`);
}

// ---------------------------------------------------------------------------
// Annotated dataset import (YOLO txt, COCO JSON, dataset.json)
// ---------------------------------------------------------------------------
function extOf(name: string): string {
  const i = name.lastIndexOf('.');
  return i >= 0 ? name.slice(i + 1).toLowerCase() : '';
}

const IMAGE_IMPORT_EXTS = new Set(['png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp']);

async function handleImportFiles(files: File[]): Promise<void> {
  if (files.length === 0) return;
  const imageFiles = files.filter(
    (f) => f.type.startsWith('image/') || IMAGE_IMPORT_EXTS.has(extOf(f.name)),
  );
  const jsonFiles = files.filter((f) => extOf(f.name) === 'json');
  const txtFiles = files.filter((f) => extOf(f.name) === 'txt' || extOf(f.name) === 'names');
  const imageByName = new Map<string, File>();
  for (const f of imageFiles) imageByName.set(f.name.toLowerCase(), f);

  datasetImportStatus.textContent = 'Reading import files…';
  try {
    let parsed;
    if (jsonFiles.length > 0) {
      const jsonFile = jsonFiles[0] as File;
      let raw: unknown;
      try {
        raw = JSON.parse(await jsonFile.text());
      } catch {
        throw new Error(`${jsonFile.name} is not valid JSON`);
      }
      const probe = raw as { annotations?: unknown; categories?: unknown } | null;
      if (probe && Array.isArray(probe.annotations) && Array.isArray(probe.categories)) {
        parsed = parseCocoJson(raw);
      } else {
        parsed = parseDectJson(raw);
      }
    } else if (txtFiles.length > 0) {
      const labels: YoloLabelFile[] = [];
      let classesText: string | null = null;
      for (const f of txtFiles) {
        const lower = f.name.toLowerCase();
        const text = await f.text();
        if (lower === 'classes.txt' || lower === 'obj.names' || lower === 'classes.names') {
          classesText = text;
        } else {
          labels.push({ name: f.name, text });
        }
      }
      if (labels.length === 0) {
        throw new Error('Only a classes file was found; add the YOLO .txt label files and images.');
      }
      const dims: Record<string, { w: number; h: number }> = {};
      for (const [name, f] of imageByName) {
        try {
          const imgEl = await loadImageFromFile(f);
          const w = imgEl.naturalWidth || imgEl.width;
          const h = imgEl.naturalHeight || imgEl.height;
          if (w > 0 && h > 0) dims[name] = { w, h };
        } catch {
          // Unreadable image; parseYoloLabels reports it as a missing match.
        }
      }
      const classes = classesText ? classNamesFromText(classesText) : [];
      parsed = parseYoloLabels(labels, classes, dims);
    } else {
      throw new Error(
        'Add a JSON file (COCO or dataset.json) or YOLO .txt labels together with the images.',
      );
    }

    const mergedClasses = [...state.classes];
    const classIndex = (name: string): number => {
      let idx = mergedClasses.indexOf(name);
      if (idx < 0) {
        mergedClasses.push(name);
        idx = mergedClasses.length - 1;
      }
      return idx;
    };
    const classMap = parsed.classes.map((c) => classIndex(c));
    const warnings: string[] = [...parsed.warnings];
    let imported = 0;
    let boxesAdded = 0;
    let missingImages = 0;

    for (const item of parsed.items) {
      datasetImportStatus.textContent = `Importing ${item.name}…`;
      const file = imageByName.get(item.name.toLowerCase());
      if (!file) {
        missingImages++;
        continue;
      }
      try {
        const imgEl = await loadImageFromFile(file);
        const dw = imgEl.naturalWidth || imgEl.width;
        const dh = imgEl.naturalHeight || imgEl.height;
        if (!(dw > 0) || !(dh > 0)) throw new Error('could not read image dimensions');
        let boxes = item.boxes;
        if (item.w > 0 && item.h > 0 && (Math.abs(item.w - dw) > 1 || Math.abs(item.h - dh) > 1)) {
          const sx = dw / item.w;
          const sy = dh / item.h;
          boxes = boxes.map((b) => ({ cls: b.cls, x1: b.x1 * sx, y1: b.y1 * sy, x2: b.x2 * sx, y2: b.y2 * sy }));
        }
        const entry = await uploadImage(file, dw, dh);
        entry.boxes = boxes
          .map((b) => ({
            cls: classMap[b.cls] ?? 0,
            x1: Math.max(0, Math.min(dw, b.x1)),
            y1: Math.max(0, Math.min(dh, b.y1)),
            x2: Math.max(0, Math.min(dw, b.x2)),
            y2: Math.max(0, Math.min(dh, b.y2)),
          }))
          .filter((b) => b.x2 - b.x1 >= 1 && b.y2 - b.y1 >= 1);
        boxesAdded += entry.boxes.length;
        state.images.push(entry);
        imported++;
      } catch (e) {
        warnings.push(`${item.name}: ${errorMessage(e)}`);
      }
    }
    state.classes = mergedClasses;
    if (imported > 0) {
      refreshDatasetViews();
      markDatasetChanged();
    }
    const fmtLabel =
      parsed.format === 'coco' ? 'COCO JSON' : parsed.format === 'yolo' ? 'YOLO labels' : 'dataset.json';
    let msg = `Imported ${plural(imported, 'image')} · ${plural(boxesAdded, 'box', 'boxes')} · ${plural(state.classes.length, 'class', 'classes')} from ${fmtLabel}.`;
    if (missingImages > 0) msg += ` ${missingImages} image(s) had no file in the drop.`;
    if (warnings.length > 0) msg += ` ${warnings.length} warning(s): ${warnings[0]}`;
    datasetImportStatus.textContent = msg;
    if (imported === 0) {
      showBanner(`Import found nothing usable. ${warnings[0] ?? 'Check that images and labels are named alike.'}`);
    }
  } catch (e) {
    const msg = errorMessage(e);
    datasetImportStatus.textContent = `Import failed: ${msg}`;
    showBanner(`Import failed: ${msg}`);
  }
}

function syncTrainModelNote(): void {
  const kind: ModelKind = trainModelSsdlite.checked ? 'ssdlite-head' : 'dect-nano';
  trainModelNote.textContent =
    kind === 'ssdlite-head'
      ? 'SSDLite + trained head: SSDLite proposes boxes on every image (a few seconds each), then a softmax head is trained on your annotated patches plus background proposals. On Detect it labels the boxes SSDLite proposes with your classes.'
      : 'dect-nano trains a 6,296-weight grid detector with the Rust/WASM kernel; weights are saved as model.json after training.';
}

// ---------------------------------------------------------------------------
// Samples
// ---------------------------------------------------------------------------
let samples: SampleItem[] = [];
let samplesLoaded = false;
let samplesError: string | null = null;
let samplesPromise: Promise<void> | null = null;

async function loadSamples(): Promise<void> {
  if (samplesLoaded) {
    renderDetectSampleSelect();
    renderDatasetSamplesPanel();
    return;
  }
  if (samplesPromise) return samplesPromise;
  const task = (async () => {
    try {
      const res = await getSamples();
      samples = res.items;
      samplesLoaded = true;
      samplesError = null;
    } catch (e) {
      samplesError = errorMessage(e);
    }
    renderDetectSampleSelect();
    renderDatasetSamplesPanel();
  })();
  samplesPromise = task;
  try {
    await task;
  } finally {
    if (samplesPromise === task) samplesPromise = null;
  }
}

let sourceSheetOpen = false;
let sourceSheetReturnFocus: HTMLElement | null = null;

function setSourcePanelOpen(open: boolean): void {
  if (open === sourceSheetOpen) return;
  sourceSheetOpen = open;
  detectSourcePanel.classList.toggle('open', open);
  detectPickBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  const background = Array.from(
    document.querySelectorAll<HTMLElement>(
      '.topbar, .tabs, #view-detect > .stage-col, #view-detect > .control-col, #view-detect > .results-col',
    ),
  );
  for (const node of background) (node as HTMLElement & { inert: boolean }).inert = open;
  if (open) {
    sourceSheetReturnFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : detectPickBtn;
    detectDropzone.focus();
  } else {
    const back = sourceSheetReturnFocus;
    sourceSheetReturnFocus = null;
    if (back && back.isConnected && back.getClientRects().length > 0) back.focus();
  }
}

function trapFocus(container: HTMLElement, ev: KeyboardEvent): void {
  const focusables = Array.from(
    container.querySelectorAll<HTMLElement>(
      'a[href], button, input, select, textarea, canvas[tabindex], [tabindex]:not([tabindex="-1"])',
    ),
  ).filter((node) => !node.hasAttribute('disabled') && node.getClientRects().length > 0);
  if (focusables.length === 0) {
    ev.preventDefault();
    return;
  }
  const first = focusables[0] as HTMLElement;
  const last = focusables[focusables.length - 1] as HTMLElement;
  const active = document.activeElement;
  if (!container.contains(active)) {
    ev.preventDefault();
    (ev.shiftKey ? last : first).focus();
    return;
  }
  if (ev.shiftKey && active === first) {
    ev.preventDefault();
    last.focus();
  } else if (!ev.shiftKey && active === last) {
    ev.preventDefault();
    first.focus();
  }
}

function renderDetectSamplesGrid(): void {
  detectSamplesGrid.replaceChildren();
  for (const item of samples) {
    const btn = el('button', 'detect-thumb');
    btn.type = 'button';
    btn.title = `Detect on sample ${item.name}`;
    btn.setAttribute('aria-label', `Load sample ${item.name}`);
    const img = el('img');
    img.src = resolveSampleUrl(item.url);
    img.alt = item.name;
    img.loading = 'lazy';
    btn.append(img);
    btn.addEventListener('click', () => void loadDetectSample(item));
    detectSamplesGrid.append(btn);
  }
}

function renderDetectSampleSelect(): void {
  renderDetectSamplesGrid();
  detectSampleSelect.replaceChildren();
  const placeholder = el('option', undefined);
  placeholder.value = '';
  if (!samplesLoaded) {
    placeholder.textContent = samplesError ? 'samples unavailable' : 'loading samples…';
  } else if (samples.length === 0) {
    placeholder.textContent = 'no samples available';
  } else {
    placeholder.textContent = 'choose a sample…';
  }
  detectSampleSelect.append(placeholder);

  const groups = new Map<string, HTMLOptGroupElement>();
  samples.forEach((item, idx) => {
    let group = groups.get(item.group);
    if (!group) {
      group = document.createElement('optgroup');
      const label = item.group || 'samples';
      group.label = label.charAt(0).toUpperCase() + label.slice(1);
      groups.set(item.group, group);
      detectSampleSelect.append(group);
    }
    const opt = el('option', undefined, item.name);
    opt.value = String(idx);
    group.append(opt);
  });
}

function renderDatasetSamplesPanel(): void {
  datasetSamplesGrid.replaceChildren();
  if (samplesError && !samplesLoaded) {
    datasetSamplesEmpty.hidden = false;
    datasetSamplesEmpty.textContent = `Could not load samples: ${samplesError}`;
    return;
  }
  if (!samplesLoaded) {
    datasetSamplesEmpty.hidden = false;
    datasetSamplesEmpty.textContent = 'Loading samples…';
    return;
  }
  if (samples.length === 0) {
    datasetSamplesEmpty.hidden = false;
    datasetSamplesEmpty.textContent = 'No sample images found.';
    return;
  }
  datasetSamplesEmpty.hidden = true;
  for (const item of samples) {
    const btn = el('button', 'sample-card');
    btn.type = 'button';
    btn.title = `Add sample ${item.name}`;
    const img = el('img');
    img.src = resolveSampleUrl(item.url);
    img.alt = item.name;
    img.loading = 'lazy';
    const label = el('span', 'thumb-name', item.name);
    btn.append(img, label);
    btn.addEventListener('click', () => void addSampleToDataset(item, btn));
    datasetSamplesGrid.append(btn);
  }
}

async function addSampleToDataset(item: SampleItem, btn: HTMLButtonElement): Promise<void> {
  btn.disabled = true;
  datasetStatus.textContent = `Adding sample ${item.name}…`;
  try {
    const entry = await addSample(item.name);
    state.images.push(entry);
    refreshDatasetViews();
    markDatasetChanged();
    datasetStatus.textContent = `Added sample ${item.name} (id ${entry.id})`;
  } catch (e) {
    const msg = errorMessage(e);
    datasetStatus.textContent = `Failed to add ${item.name}: ${msg}`;
    showBanner(`Add sample failed: ${msg}`);
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Annotation editor
// ---------------------------------------------------------------------------
let editorHandle: EditorHandle | null = null;
let editingImageId: string | null = null;
let editorOpenToken = 0;

let editorReturnFocus: HTMLElement | null = null;

function setEditorBackgroundInert(inert: boolean): void {
  const nodes = Array.from(
    document.querySelectorAll<HTMLElement>('.topbar, .tabs, #dataset-images-panel, .classes-block'),
  );
  for (const node of nodes) (node as HTMLElement & { inert: boolean }).inert = inert;
}

function renderEditorBoxList(): void {
  editorBoxList.replaceChildren();
  if (editingImageId === null) return;
  const image = state.images.find((i) => i.id === editingImageId);
  if (!image) return;
  if (image.boxes.length === 0) {
    editorBoxList.append(
      el('p', 'muted small', 'No boxes yet. Drag on the photo to draw one, or press N.'),
    );
    return;
  }
  image.boxes.forEach((b, i) => {
    const row = el('div', 'box-row');
    const label = el(
      'button',
      'box-row-main',
      `Box ${i + 1} · ${state.classes[b.cls] ?? `class ${b.cls}`} · ${Math.round(b.x2 - b.x1)}×${Math.round(b.y2 - b.y1)}`,
    );
    label.type = 'button';
    label.addEventListener('click', () => editorHandle?.selectBox(i));
    const del = el('button', 'box-row-del', 'Delete');
    del.type = 'button';
    del.setAttribute('aria-label', `Delete box ${i + 1}`);
    del.addEventListener('click', () => {
      editorHandle?.selectBox(i);
      editorHandle?.deleteSelected();
    });
    row.append(label, del);
    editorBoxList.append(row);
  });
}

function closeEditor(): void {
  editorOpenToken++;
  const wasOpen = !datasetEditor.hidden || editingImageId !== null;
  if (editorHandle) {
    editorHandle.destroy();
    editorHandle = null;
  }
  editingImageId = null;
  datasetEditor.hidden = true;
  datasetImagesPanel.hidden = false;
  editorClassSelect.replaceChildren();
  editorDeleteBtn.disabled = true;
  editorBoxList.replaceChildren();
  setEditorBackgroundInert(false);
  if (wasOpen) {
    let target: HTMLElement | null =
      editorReturnFocus && editorReturnFocus.isConnected ? editorReturnFocus : null;
    editorReturnFocus = null;
    if (!target) {
      target = datasetGrid.querySelector<HTMLElement>('.image-card .image-actions button');
    }
    if (target) target.focus();
  }
}

async function openEditorForImage(imageId: string): Promise<void> {
  const returnFocus =
    document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const image = state.images.find((i) => i.id === imageId);
  if (!image) {
    showBanner('Image not found in dataset.');
    return;
  }
  showTab('dataset');
  closeEditor();
  const token = ++editorOpenToken;

  let img: HTMLImageElement;
  try {
    img = await loadImageFromUrl(fileUrl(`state/${image.file}`));
  } catch (e) {
    showBanner(`Could not load image: ${errorMessage(e)}`);
    return;
  }
  if (token !== editorOpenToken) return;
  const current = state.images.find((i) => i.id === imageId);
  if (!current) {
    showBanner('Image is no longer in the dataset.');
    return;
  }

  editingImageId = imageId;
  datasetImagesPanel.hidden = true;
  datasetEditor.hidden = false;
  editorTitle.textContent = `Edit annotations: ${current.name}`;
  editorDeleteBtn.disabled = true;
  editorCoords.textContent = 'no selection';
  updateSaveStatusText(
    savedRevision >= datasetRevision ? 'saved' : 'saving…',
    savedRevision >= datasetRevision ? 'ok' : 'saving',
  );

  editorHandle = openEditor(editorCanvas, img, current.boxes, {
    classes: [...state.classes],
    onSave: (boxes: Box[]) => {
      const target = state.images.find((i) => i.id === editingImageId);
      if (!target) return;
      if (state.classes.length === 0 && boxes.length > 0) {
        state.classes = ['object'];
        editorHandle?.setClasses(state.classes);
        populateEditorClassSelect();
      }
      target.boxes = boxes;
      renderDatasetSummary();
      renderDatasetGrid();
      renderTrainStats();
      renderClassChips();
      renderEditorBoxList();
      markDatasetChanged();
    },
    onSelect: (box: Box | null) => {
      editorDeleteBtn.disabled = box === null;
      if (box) {
        const opt = Array.from(editorClassSelect.options).find((o) => o.value === String(box.cls));
        if (opt) editorClassSelect.value = opt.value;
      }
    },
    onStatus: (text: string) => {
      editorCoords.textContent = text;
    },
  });
  populateEditorClassSelect();
  editorReturnFocus = returnFocus;
  setEditorBackgroundInert(true);
  renderEditorBoxList();
  editorCanvas.focus();
}

// ---------------------------------------------------------------------------
// Detect: samples, dataset thumbnails, dropzone, file input
// ---------------------------------------------------------------------------
const detectModes: Record<DetectMode, string> = {
  custom: 'custom model',
  'base-yolo': 'base LibreYOLO26 (COCO)',
  'base-ssdlite': 'base SSDLite (COCO)',
};

function currentMode(): DetectMode {
  const v = detectModeSelect.value;
  if (v === 'custom') return 'custom';
  if (v === 'base-ssdlite') return 'base-ssdlite';
  return 'base-yolo';
}

function readConfidence(): number {
  const v = Number(detectConfInput.value);
  return Number.isFinite(v) ? Math.min(0.95, Math.max(0.05, v)) : 0.25;
}

function sourceLabel(src: DetectSource): string {
  if (!src) return 'No image loaded.';
  if (src.kind === 'file') return `File: ${src.file.name}`;
  if (src.kind === 'sample') return `Sample: ${src.name}`;
  const im = state.images.find((i) => i.id === src.id);
  return `Dataset: ${im?.name ?? src.id}`;
}

function drawPlainPreview(img: HTMLImageElement): void {
  detectCanvas.width = img.naturalWidth || img.width || 640;
  detectCanvas.height = img.naturalHeight || img.height || 360;
  const ctx = detectCanvas.getContext('2d');
  if (ctx) ctx.drawImage(img, 0, 0, detectCanvas.width, detectCanvas.height);
}

async function loadDetectFromDataset(image: DatasetImage): Promise<void> {
  try {
    const img = await loadImageFromUrl(fileUrl(`state/${image.file}`));
    setDetectImage(img, { kind: 'dataset', id: image.id });
  } catch (e) {
    showBanner(`Could not load image: ${errorMessage(e)}`);
  }
}

async function loadDetectFile(file: File): Promise<void> {
  try {
    const img = await loadImageFromFile(file);
    setDetectImage(img, { kind: 'file', file });
  } catch (e) {
    showBanner(`Could not load image: ${errorMessage(e)}`);
  }
}

async function loadDetectSample(item: SampleItem): Promise<void> {
  try {
    const img = await loadImageFromUrl(resolveSampleUrl(item.url));
    setDetectImage(img, { kind: 'sample', name: item.name });
  } catch (e) {
    showBanner(`Could not load sample: ${errorMessage(e)}`);
  }
}

let suppressNextAutoRun = false;

function setDetectImage(img: HTMLImageElement, source: DetectSource): void {
  detectImg = img;
  detectSource = source;
  setSourcePanelOpen(false);
  drawPlainPreview(img);
  detectEmpty.hidden = true;
  detectCanvas.setAttribute(
    'aria-label',
    `Detection preview of ${sourceLabel(source)}, running detection`,
  );
  detectPreviewCopy.textContent = `${sourceLabel(source)} · ${img.naturalWidth}×${img.naturalHeight}`;
  detectResultsBody.replaceChildren();
  detectResultsEmpty.hidden = false;
  detectResultsEmpty.textContent = 'Running detection…';
  detectBenchResult.textContent = '';
  detectLatency.textContent = 'Running…';
  syncDetectButtons();
  if (suppressNextAutoRun) {
    suppressNextAutoRun = false;
    return;
  }
  void runDetect();
}

// ---------------------------------------------------------------------------
// Detect: runners
// ---------------------------------------------------------------------------
let customRunner: CustomRunner | null = null;
let customRunnerPromise: Promise<CustomRunner> | null = null;
let modelGeneration = 0;

let baseRunner: BaseRunner | null = null;
let baseRunnerPromise: Promise<BaseRunner> | null = null;

let yoloRunner: YoloRunner | null = null;
let yoloRunnerPromise: Promise<YoloRunner> | null = null;

function invalidateCustomRunner(): void {
  modelGeneration++;
  customRunnerPromise = null;
  headCache = null;
  if (currentMode() === 'custom' && detectRunning) {
    detectRunToken++;
    detectRunning = false;
  }
  if (customRunner) {
    customRunner.dispose();
    customRunner = null;
  }
}

async function ensureCustomRunner(): Promise<CustomRunner> {
  if (!state.model) {
    throw new Error(
      'No custom model yet. Annotate images in Dataset, then train a model in Train.',
    );
  }
  if (customRunner) return customRunner;
  if (customRunnerPromise) return customRunnerPromise;

  const generation = modelGeneration;
  const task = (async () => {
    const modelFile = await getModel();
    if (generation !== modelGeneration) {
      throw new Error('Model changed while loading; please retry.');
    }
    const weights = decodeWeightsB64(modelFile.weights_b64, modelFile.weight_count);
    const onnxBytes = buildDectOnnx(weights, modelFile.n_classes);
    if (generation !== modelGeneration) {
      throw new Error('Model changed while loading; please retry.');
    }
    const runner = await createCustomRunner(onnxBytes);
    if (generation !== modelGeneration) {
      runner.dispose();
      throw new Error('Model changed while loading; please retry.');
    }
    customRunner = runner;
    return runner;
  })();
  customRunnerPromise = task;
  try {
    return await task;
  } catch (e) {
    if (customRunnerPromise === task) customRunnerPromise = null;
    throw e;
  }
}

let headCache: { generation: number; weights: Float64Array; nClasses: number } | null = null;

function modelKind(model: ModelSummary | ModelFile | null): ModelKind {
  return model?.kind === 'ssdlite-head' ? 'ssdlite-head' : 'dect-nano';
}

async function loadHead(): Promise<{ weights: Float64Array; nClasses: number }> {
  const generation = modelGeneration;
  if (headCache && headCache.generation === generation) return headCache;
  const modelFile = await getModel();
  if (modelKind(modelFile) !== 'ssdlite-head') {
    throw new Error('The saved model is not an SSDLite head.');
  }
  const weights = decodeWeightsB64(modelFile.weights_b64, modelFile.weight_count);
  if (generation !== modelGeneration) {
    throw new Error('Model changed while loading; please retry.');
  }
  const cache = { generation, weights, nClasses: modelFile.n_classes };
  headCache = cache;
  return cache;
}

/** SSDLite proposes boxes, the trained head labels each proposal with our classes. */
async function detectWithHead(img: HTMLImageElement, conf: number): Promise<Detection[]> {
  const model = state.model;
  if (!model) throw new Error('No custom model available.');
  const head = await loadHead();
  const runner = await ensureBaseRunner();
  const proposals = await runner.detect(img);
  const { data, w, h } = imageToRgb(img);
  return classifyProposals(
    { data, w, h },
    dedupeProposals(proposals.map((p) => ({ score: p.score, box: p.box }))),
    head.weights,
    head.nClasses,
    conf,
  );
}

/** Run the custom model whatever its kind (dect-nano ONNX run or SSDLite head). */
async function runCustomDetect(img: HTMLImageElement, conf: number): Promise<Detection[]> {
  const model = state.model;
  if (!model) throw new Error('No custom model available.');
  if (modelKind(model) === 'ssdlite-head') return detectWithHead(img, conf);
  const runner = await ensureCustomRunner();
  return detectCustom(runner, img, model.n_classes, conf);
}

async function ensureBaseRunner(): Promise<BaseRunner> {
  if (baseRunner) return baseRunner;
  if (baseRunnerPromise) return baseRunnerPromise;
  const task = createBaseRunner().then((runner) => {
    baseRunner = runner;
    return runner;
  });
  baseRunnerPromise = task;
  try {
    return await task;
  } catch (e) {
    if (baseRunnerPromise === task) baseRunnerPromise = null;
    throw e;
  }
}

async function ensureYoloRunner(): Promise<YoloRunner> {
  if (yoloRunner) return yoloRunner;
  if (yoloRunnerPromise) return yoloRunnerPromise;
  const task = createYoloRunner().then((runner) => {
    yoloRunner = runner;
    return runner;
  });
  yoloRunnerPromise = task;
  try {
    return await task;
  } catch (e) {
    if (yoloRunnerPromise === task) yoloRunnerPromise = null;
    throw e;
  }
}

// ---------------------------------------------------------------------------
// Detect: run + results
// ---------------------------------------------------------------------------
let detectImg: HTMLImageElement | null = null;
let detectSource: DetectSource = null;
let detectRunToken = 0;
let detectRunning = false;

function syncDetectButtons(): void {
  const hasImg = detectImg !== null;
  const mode = currentMode();
  const ready = mode === 'custom' ? state.model !== null : true;
  detectRunBtn.disabled = !hasImg || detectRunning;
  detectBenchBtn.disabled = !hasImg || detectRunning || !ready;
  detectCompareBtn.disabled = !hasImg || detectRunning || state.model === null;
  detectEditBtn.disabled = !hasImg;
  detectNoModel.hidden = state.model !== null;
}

function syncModeSelect(): void {
  const hasModel = state.model !== null;
  for (const opt of Array.from(detectModeSelect.options)) {
    if (opt.value === 'custom') {
      opt.disabled = !hasModel;
      opt.textContent = `Custom model · ${state.model && modelKind(state.model) === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano'}`;
    }
  }
  if (!hasModel && detectModeSelect.value === 'custom') {
    detectModeSelect.value = 'base-yolo';
  }
  syncDetectButtons();
}

function renderCustomResults(dets: Detection[]): void {
  detectResultsBody.replaceChildren();
  if (dets.length === 0) {
    detectResultsEmpty.hidden = false;
    detectResultsEmpty.textContent = 'No detections above the confidence threshold.';
    return;
  }
  detectResultsEmpty.hidden = true;
  for (const d of dets) {
    const tr = el('tr');
    const tdClass = el('td');
    const chip = el('span', 'class-chip', state.classes[d.cls] ?? `class ${d.cls}`);
    applyChipColor(chip, d.cls);
    tdClass.append(chip);

    const tdConf = el('td', 'num', d.conf.toFixed(3));
    const tdBox = el(
      'td',
      'mono',
      `[${Math.round(d.x1)}, ${Math.round(d.y1)}, ${Math.round(d.x2)}, ${Math.round(d.y2)}]`,
    );
    tr.append(tdClass, tdConf, tdBox);
    detectResultsBody.append(tr);
  }
}

function renderBaseResults(dets: BaseDetection[], img: HTMLImageElement): void {
  detectResultsBody.replaceChildren();
  if (dets.length === 0) {
    detectResultsEmpty.hidden = false;
    detectResultsEmpty.textContent = 'No detections above the confidence threshold.';
    return;
  }
  detectResultsEmpty.hidden = true;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  for (const d of dets) {
    const tr = el('tr');
    const tdClass = el('td');
    const chip = el('span', 'class-chip', d.label);
    applyChipColor(chip, d.classId);
    tdClass.append(chip);

    const tdConf = el('td', 'num', d.score.toFixed(3));
    const x1 = Math.round(d.box[1] * w);
    const y1 = Math.round(d.box[0] * h);
    const x2 = Math.round(d.box[3] * w);
    const y2 = Math.round(d.box[2] * h);
    const tdBox = el('td', 'mono', `[${x1}, ${y1}, ${x2}, ${y2}]`);
    tr.append(tdClass, tdConf, tdBox);
    detectResultsBody.append(tr);
  }
}

async function runDetect(): Promise<void> {
  const img = detectImg;
  if (!img) return;
  const token = ++detectRunToken;
  const mode = currentMode();

  if (mode === 'custom' && !state.model) {
    detectRunning = false;
    drawPlainPreview(img);
    detectResultsBody.replaceChildren();
    detectResultsEmpty.hidden = false;
    detectResultsEmpty.textContent =
      'No custom model yet. Annotate images in Dataset and train a model in Train.';
    detectLatency.textContent = 'Custom model unavailable.';
    detectStatus.textContent = '';
    detectNoModel.hidden = false;
    syncDetectButtons();
    return;
  }

  detectRunning = true;
  syncDetectButtons();
  detectStatus.innerHTML = '<span class="spinner" aria-hidden="true"></span>running…';
  detectResultsBody.replaceChildren();
  detectResultsEmpty.hidden = false;
  detectResultsEmpty.textContent = 'Running detection…';
  detectLatency.textContent = `${detectModes[mode]} running…`;

  const conf = readConfidence();
  const started = performance.now();

  try {
    if (mode === 'custom') {
      const model = state.model;
      if (!model) throw new Error('No custom model available.');
      const kind = modelKind(model);
      if (kind === 'dect-nano' && customRunner === null) {
        detectStatus.innerHTML =
          '<span class="spinner" aria-hidden="true"></span>loading custom model…';
      } else if (kind === 'ssdlite-head') {
        detectStatus.innerHTML =
          '<span class="spinner" aria-hidden="true"></span>loading SSDLite + head…';
      }
      const detections = await runCustomDetect(img, conf);
      const ms = performance.now() - started;
      if (token !== detectRunToken || detectImg !== img) return;
      detectCanvas.width = img.naturalWidth || img.width;
      detectCanvas.height = img.naturalHeight || img.height;
      drawBoxes(detectCanvas, img, detections, state.classes);
      renderCustomResults(detections);
      detectCanvas.setAttribute(
        'aria-label',
        `Detection preview of ${sourceLabel(detectSource)} · ${plural(detections.length, 'detection')}`,
      );
      detectLatency.textContent = `${fmtNum(ms)} ms · custom ${kind === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano'} · ${plural(detections.length, 'detection')}`;
      detectStatus.textContent = `done in ${fmtNum(ms)} ms`;
    } else if (mode === 'base-yolo') {
      if (yoloRunner === null) {
        detectStatus.innerHTML =
          '<span class="spinner" aria-hidden="true"></span>loading base LibreYOLO26…';
      }
      const runner = await ensureYoloRunner();
      if (token !== detectRunToken) return;
      const detections = await runner.detect(img, conf);
      const ms = performance.now() - started;
      if (token !== detectRunToken || detectImg !== img) return;
      detectCanvas.width = img.naturalWidth || img.width;
      detectCanvas.height = img.naturalHeight || img.height;
      drawBaseDetections(detectCanvas, img, detections, conf);
      renderBaseResults(detections, img);
      detectCanvas.setAttribute(
        'aria-label',
        `Detection preview of ${sourceLabel(detectSource)} · ${plural(detections.length, 'detection')}`,
      );
      detectLatency.textContent = `${fmtNum(ms)} ms · LibreYOLO26 (COCO) · ${plural(detections.length, 'detection')}`;
      detectStatus.textContent = `done in ${fmtNum(ms)} ms`;
    } else {
      if (baseRunner === null) {
        detectStatus.innerHTML =
          '<span class="spinner" aria-hidden="true"></span>loading base SSDLite…';
      }
      const runner = await ensureBaseRunner();
      if (token !== detectRunToken) return;
      const all = await runner.detect(img);
      const ms = performance.now() - started;
      if (token !== detectRunToken || detectImg !== img) return;
      const kept = all.filter((d) => d.score >= conf).sort((a, b) => b.score - a.score);
      detectCanvas.width = img.naturalWidth || img.width;
      detectCanvas.height = img.naturalHeight || img.height;
      drawBaseDetections(detectCanvas, img, kept, conf);
      renderBaseResults(kept, img);
      detectCanvas.setAttribute(
        'aria-label',
        `Detection preview of ${sourceLabel(detectSource)} · ${plural(kept.length, 'detection')}`,
      );
      detectLatency.textContent = `${fmtNum(ms)} ms · SSDLite (COCO) · ${plural(kept.length, 'detection')}`;
      detectStatus.textContent = `done in ${fmtNum(ms)} ms`;
    }
  } catch (e) {
    if (token !== detectRunToken) return;
    const msg = errorMessage(e);
    detectStatus.textContent = '';
    detectCanvas.setAttribute('aria-label', `Detection preview of ${sourceLabel(detectSource)} · detection failed`);
    detectLatency.textContent = `Detection failed: ${msg}`;
    detectResultsBody.replaceChildren();
    detectResultsEmpty.hidden = false;
    detectResultsEmpty.textContent = `Detection failed: ${msg}`;
    showBanner(`Detection failed: ${msg}`);
  } finally {
    if (token === detectRunToken) {
      detectRunning = false;
      syncDetectButtons();
    }
  }
}

function formatLatencyStats(stats: LatencyStats): string {
  return `Benchmark ×${stats.n}: mean ${fmtNum(stats.meanMs)} ms · p50 ${fmtNum(stats.p50Ms)} ms · p95 ${fmtNum(stats.p95Ms)} ms · p99 ${fmtNum(stats.p99Ms)} ms · ${stats.fps.toFixed(1)} fps`;
}

async function runDetectBenchmark(): Promise<void> {
  const img = detectImg;
  if (!img || detectRunning) return;
  const mode = currentMode();
  if (mode === 'custom' && !state.model) return;
  const model = state.model;
  const conf = readConfidence();

  detectRunning = true;
  syncDetectButtons();
  detectBenchResult.textContent = 'Benchmarking ×10…';

  try {
    if (mode === 'custom') {
      if (!model) return;
      const kind = modelKind(model);
      const stats =
        kind === 'ssdlite-head'
          ? await benchmark(() => detectWithHead(img, conf), 3)
          : await benchmark(() => runCustomDetect(img, conf), 10);
      detectBenchResult.textContent = formatLatencyStats(stats);
    } else if (mode === 'base-yolo') {
      const runner = await ensureYoloRunner();
      const stats = await benchmark(() => runner.detect(img, conf), 10);
      detectBenchResult.textContent = formatLatencyStats(stats);
    } else {
      const runner = await ensureBaseRunner();
      const stats = await benchmark(() => runner.detect(img), 10);
      detectBenchResult.textContent = formatLatencyStats(stats);
    }
  } catch (e) {
    const msg = errorMessage(e);
    detectBenchResult.textContent = `Benchmark failed: ${msg}`;
    showBanner(`Benchmark failed: ${msg}`);
  } finally {
    detectRunning = false;
    syncDetectButtons();
  }
}

async function openDetectImageInEditor(): Promise<void> {
  const img = detectImg;
  const src = detectSource;
  if (!img || !src) return;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  detectEditBtn.disabled = true;
  try {
    let target: DatasetImage | undefined;
    if (src.kind === 'dataset') {
      target = state.images.find((i) => i.id === src.id);
      if (!target) throw new Error('Dataset image no longer exists; reload it from the list.');
    } else if (src.kind === 'sample') {
      target = state.images.find((i) => i.name === src.name);
      if (!target) {
        target = await addSample(src.name);
        state.images.push(target);
        refreshDatasetViews();
        await flushDatasetSave();
      }
    } else {
      target = state.images.find((i) => i.name === src.file.name && i.w === w && i.h === h);
      if (!target) {
        target = await uploadImage(src.file, w, h);
        state.images.push(target);
        refreshDatasetViews();
        await flushDatasetSave();
      }
    }
    await openEditorForImage(target.id);
  } catch (e) {
    showBanner(`Could not open editor: ${errorMessage(e)}`);
  } finally {
    detectEditBtn.disabled = detectImg === null;
  }
}

// ---------------------------------------------------------------------------
// Bundled sample dataset + base-vs-custom comparison
// ---------------------------------------------------------------------------
interface HoldoutImage {
  name: string;
  url: string;
}

let holdoutImages: HoldoutImage[] = [];

async function loadSampleSet(): Promise<boolean> {
  datasetStatus.textContent = 'Loading sample dataset…';
  try {
    const res = await loadSampleDataset('field-marks');
    state.classes = res.classes;
    state.images = res.images;
    if (res.holdout.length > 0) holdoutImages = res.holdout;
    savedRevision = datasetRevision;
    updateSaveStatusText('saved', 'ok');
    refreshDatasetViews();
    syncModeSelect();
    syncDetectButtons();
    if (
      trainEpochsInput.value === '30' &&
      trainLrInput.value === '0.001' &&
      trainBatchInput.value === '8'
    ) {
      trainEpochsInput.value = '150';
      trainLrInput.value = '0.01';
      trainBatchInput.value = '2';
    }
    updateTrainControls();
    let msg = `Sample dataset loaded: ${plural(res.added, 'image')} and ${plural(state.classes.length, 'class', 'classes')}, ${plural(totalBoxes(), 'box', 'boxes')}.`;
    if (res.skipped > 0) msg += ` ${res.skipped} image(s) were already in the dataset.`;
    datasetStatus.textContent = msg;
    return true;
  } catch (e) {
    const msg = errorMessage(e);
    datasetStatus.textContent = `Could not load sample dataset: ${msg}`;
    showBanner(`Could not load sample dataset: ${msg}`);
    return false;
  }
}

async function runCompare(): Promise<void> {
  const img = detectImg;
  if (!img || !state.model) return;
  const conf = readConfidence();
  comparePanel.hidden = false;
  compareNote.textContent = 'Comparing the base detector with your model…';
  try {
    const yolo = await ensureYoloRunner();
    const baseDets = await yolo.detect(img, conf);
    if (!state.model) throw new Error('No custom model available.');
    const customDets = await runCustomDetect(img, conf);
    const w = img.naturalWidth || img.width || 640;
    const h = img.naturalHeight || img.height || 400;
    compareBaseCanvas.width = w;
    compareBaseCanvas.height = h;
    compareCustomCanvas.width = w;
    compareCustomCanvas.height = h;
    drawBaseDetections(compareBaseCanvas, img, baseDets, conf);
    drawBoxes(compareCustomCanvas, img, customDets, state.classes);
    compareBaseCap.textContent = `LibreYOLO26 (base) · ${plural(baseDets.length, 'detection')}`;
    compareCustomCap.textContent = `Your model · ${plural(customDets.length, 'detection')}`;
    const baseNames = baseDets
      .slice(0, 6)
      .map((d) => d.label)
      .join(', ');
    const customNames = customDets
      .slice(0, 6)
      .map((d) => state.classes[d.cls] ?? `class ${d.cls}`)
      .join(', ');
    compareBaseCanvas.setAttribute(
      'aria-label',
      `Base model output: ${plural(baseDets.length, 'detection')}${baseNames ? `, ${baseNames}` : ''}`,
    );
    compareCustomCanvas.setAttribute(
      'aria-label',
      `Custom model output: ${plural(customDets.length, 'detection')}${customNames ? `, ${customNames}` : ''}`,
    );
    compareNote.textContent = `Base model labels COCO objects it was trained on; your model only knows ${state.classes.length} classe${state.classes.length === 1 ? '' : 's'}: ${state.classes.join(', ')}.`;
  } catch (e) {
    comparePanel.hidden = true;
    compareNote.textContent = '';
    showBanner(`Compare failed: ${errorMessage(e)}`);
  } finally {
    syncDetectButtons();
  }
}

async function compareOnNewImage(): Promise<void> {
  if (!state.model) return;
  try {
    if (holdoutImages.length === 0) {
      const list = await getDatasets();
      const ds = list.items.find((d) => d.id === 'field-marks') ?? list.items[0];
      if (ds) {
        holdoutImages = ds.holdout.map((name) => ({
          name,
          url: holdoutUrl(ds.id, name),
        }));
      }
    }
    const item = holdoutImages[0];
    if (!item) throw new Error('No holdout image found. Load the sample dataset first.');
    const res = await fetch(resolveSampleUrl(item.url));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const file = new File([blob], item.name, { type: blob.type || 'image/png' });
    showTab('detect');
    suppressNextAutoRun = true;
    await loadDetectFile(file);
    detectLatency.textContent = 'Comparing base and custom models…';
    comparePanel.hidden = false;
    await runCompare();
  } catch (e) {
    showBanner(`Could not open the comparison image: ${errorMessage(e)}`);
  }
}

// ---------------------------------------------------------------------------
// Train
// ---------------------------------------------------------------------------
let trainRunning = false;
let trainCancelRequested = false;
let trainElapsedTimer: number | null = null;
let trainStartTime = 0;
let lastLogEpoch = -1;
let lastLogLine: HTMLDivElement | null = null;

function setTrainInputsDisabled(disabled: boolean): void {
  for (const input of [trainEpochsInput, trainLrInput, trainBatchInput, trainSeedInput]) {
    input.disabled = disabled;
  }
}

function updateTrainControls(): void {
  const noClasses = state.classes.length < 1;
  const noBoxes = totalBoxes() < 1;
  trainStartBtn.disabled = trainRunning || noClasses || noBoxes;
  trainCancelBtn.disabled = !trainRunning;
  trainDeleteModelBtn.hidden = state.model === null;
  trainDeleteModelBtn.disabled = trainRunning || state.model === null;
  trainDownloadBundleBtn.disabled = trainRunning || state.model === null;
  trainExportCard.hidden = state.model === null;
  trainExportBtn.disabled = trainRunning || state.model === null;
  trainExportFormat.disabled = trainRunning || state.model === null;
  if (state.model) {
    trainExportNote.textContent =
      modelKind(state.model) === 'ssdlite-head'
        ? 'ONNX is the trained classifier over 8×8 patch features (the frozen SSDLite backbone stays in dect). Safetensors and JSON keep the exact float64 weights; the ZIP adds a README.'
        : 'ONNX is the full detector graph. Safetensors and JSON keep the exact float64 weights; the ZIP adds a README with layer shapes and usage.';
  }
  renderHandoff();

  trainLoadSampleBtn.hidden = trainRunning || (!noClasses && !noBoxes);

  if (trainRunning) {
    trainHint.hidden = true;
  } else if (noClasses) {
    trainHint.hidden = false;
    trainHint.textContent = 'Add at least one class in the Dataset tab to enable training.';
  } else if (noBoxes) {
    trainHint.hidden = false;
    trainHint.textContent = 'Annotate at least one box in the Dataset tab to enable training.';
  } else {
    trainHint.hidden = false;
    trainHint.textContent =
      'Ready to train. Train/val split follows the deterministic rule above; weights are saved as model.json after training.';
  }
}

function readTrainParams(): { params: TrainParams } | { error: string } {
  const invalid: HTMLInputElement[] = [];
  trainParamError.hidden = true;
  trainParamError.textContent = '';
  for (const input of [trainEpochsInput, trainLrInput, trainBatchInput, trainSeedInput]) {
    input.removeAttribute('aria-invalid');
  }

  const epochs = Number(trainEpochsInput.value);
  const lr = Number(trainLrInput.value);
  const batch = Number(trainBatchInput.value);
  const seed = Number(trainSeedInput.value);
  const errors: string[] = [];

  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 1000) {
    errors.push('Epochs must be an integer from 1 to 1000.');
    invalid.push(trainEpochsInput);
  }
  if (!Number.isFinite(lr) || lr <= 0 || lr > 1) {
    errors.push('Learning rate must be a number greater than 0 and at most 1.');
    invalid.push(trainLrInput);
  }
  if (!Number.isInteger(batch) || batch < 1 || batch > 128) {
    errors.push('Batch size must be an integer from 1 to 128.');
    invalid.push(trainBatchInput);
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
    errors.push('Seed must be an integer from 0 to 4294967295.');
    invalid.push(trainSeedInput);
  }
  for (const input of invalid) input.setAttribute('aria-invalid', 'true');

  if (errors.length > 0) return { error: errors.join(' ') };
  return { params: { epochs, lr, batch, seed } };
}

function resetTrainLog(): void {
  trainLog.replaceChildren();
  lastLogEpoch = -1;
  lastLogLine = null;
}

function appendTrainLog(p: TrainProgress): void {
  const elapsed = (performance.now() - trainStartTime) / 1000;
  const text = `epoch ${p.epoch}/${p.epochs} · loss ${fmtLoss(p.loss)} · val ${fmtLoss(p.valLoss)} · ${elapsed.toFixed(1)}s`;
  if (p.epoch === lastLogEpoch && lastLogLine) {
    lastLogLine.textContent = text;
    return;
  }
  const line = el('div', 'log-line mono', text);
  trainLog.append(line);
  lastLogLine = line;
  lastLogEpoch = p.epoch;
  trainLog.scrollTop = trainLog.scrollHeight;
}

// ---------------------------------------------------------------------------
// Loss chart: current run, previous runs, best point, interaction
// ---------------------------------------------------------------------------
interface ChartSeries {
  id: string;
  label: string;
  kind: 'current' | 'history';
  loss: number[];
  val: number[];
  record?: RunRecord;
  best: { epoch: number; value: number; metric: 'val_loss' | 'loss' } | null;
}

interface ChartGeometry {
  padL: number;
  padT: number;
  plotW: number;
  plotH: number;
  n: number;
  xFor: (i: number) => number;
  yFor: (v: number) => number;
}

const CHART = { padL: 56, padR: 18, padT: 14, padB: 30 };
const MAX_RUNS = 12;

let runs: RunRecord[] = [];
let chartSeries: ChartSeries[] = [];
let chartGeom: ChartGeometry | null = null;
let liveSeries: { id: string; loss: number[]; val: number[] } | null = null;
let chartSel: { id: string; epoch: number } | null = null;
let chartHover: { id: string; epoch: number } | null = null;
let chartShowHistory = true;

function bestPoint(
  loss: number[],
  valLoss: number[],
): { epoch: number; value: number; metric: 'val_loss' | 'loss' } | null {
  const useVal = valLoss.some((v) => Number.isFinite(v) && v > 0);
  const src = useVal ? valLoss : loss;
  let bestIdx = -1;
  let bestVal = Infinity;
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    if (v === undefined || !Number.isFinite(v)) continue;
    if (useVal && v <= 0) continue;
    if (v < bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  if (bestIdx < 0 || !Number.isFinite(bestVal)) return null;
  return { epoch: bestIdx + 1, value: bestVal, metric: useVal ? 'val_loss' : 'loss' };
}

function runLabel(rec: RunRecord): string {
  const idx = runs.findIndex((r) => r.id === rec.id);
  if (idx >= 0) return `Run ${runs.length - idx}`;
  return `Run ${rec.created.slice(11, 16)}`;
}

function buildChartSeries(): ChartSeries[] {
  const out: ChartSeries[] = [];
  let currentId: string | null = null;
  if (liveSeries) {
    out.push({
      id: liveSeries.id,
      label: 'Current run',
      kind: 'current',
      loss: liveSeries.loss,
      val: liveSeries.val,
      best: bestPoint(liveSeries.loss, liveSeries.val),
    });
    currentId = liveSeries.id;
  } else if (state.model) {
    const rid = state.model.run_id;
    const rec = rid ? runs.find((r) => r.id === rid) : undefined;
    const loss = rec ? rec.loss : state.model.loss;
    const val = rec ? rec.val_loss : state.model.val_loss;
    out.push({
      id: rid ?? 'saved-model',
      label: rec ? runLabel(rec) : 'Saved model',
      kind: 'current',
      loss,
      val,
      record: rec,
      best: bestPoint(loss, val),
    });
    currentId = rid ?? 'saved-model';
  }
  if (chartShowHistory) {
    for (const r of runs) {
      if (r.id === currentId) continue;
      out.push({
        id: r.id,
        label: runLabel(r),
        kind: 'history',
        loss: r.loss,
        val: r.val_loss,
        record: r,
        best: bestPoint(r.loss, r.val_loss),
      });
    }
  }
  return out;
}

function selectedRunRecord(): RunRecord | null {
  if (chartSel) {
    const r = runs.find((x) => x.id === chartSel?.id);
    if (r) return r;
  }
  const rid = state.model?.run_id;
  if (rid) {
    const r = runs.find((x) => x.id === rid);
    if (r) return r;
  }
  return runs[0] ?? null;
}

function activePoint(): { series: ChartSeries; epoch: number } | null {
  const ref = chartHover ?? chartSel;
  if (!ref) return null;
  const series = chartSeries.find((s) => s.id === ref.id);
  if (!series) return null;
  const len = Math.max(series.loss.length, series.val.length);
  if (len === 0) return null;
  return { series, epoch: Math.min(Math.max(1, ref.epoch), len) };
}

function drawLossChart(): void {
  const ctx = trainChart.getContext('2d');
  if (!ctx) return;
  const W = trainChart.width;
  const H = trainChart.height;
  const { padL, padR, padT, padB } = CHART;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#fffdf5';
  ctx.fillRect(padL, padT, plotW, plotH);
  ctx.strokeStyle = '#14140f';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
  ctx.font = "600 12px Barlow, ui-sans-serif, sans-serif";
  ctx.textBaseline = 'middle';

  const series = buildChartSeries();
  chartSeries = series;

  const all: number[] = [];
  let n = 0;
  for (const s of series) {
    n = Math.max(n, s.loss.length, s.val.length);
    for (const v of s.loss) if (Number.isFinite(v)) all.push(v);
    if (s.val.some((v) => Number.isFinite(v) && v > 0)) {
      for (const v of s.val) if (Number.isFinite(v) && v > 0) all.push(v);
    }
  }

  if (n === 0 || all.length === 0) {
    ctx.fillStyle = '#6d6858';
    ctx.textAlign = 'center';
    ctx.fillText('loss chart appears while training', padL + plotW / 2, padT + plotH / 2);
    ctx.textAlign = 'start';
    chartGeom = null;
    return;
  }

  let minY = Math.min(...all);
  let maxY = Math.max(...all);
  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
    minY = 0;
    maxY = 1;
  }
  const minAll = Math.min(...all);
  if (maxY - minY < 1e-6) {
    const pad = Math.max(0.05, Math.abs(maxY) * 0.1);
    minY -= pad;
    maxY += pad;
  } else {
    const pad = (maxY - minY) * 0.08;
    minY -= pad;
    maxY += pad;
  }
  if (minY < 0 && minAll >= 0) minY = 0;

  const yFor = (v: number): number => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;
  const xFor = (i: number): number => (n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);
  chartGeom = { padL, padT, plotW, plotH, n, xFor, yFor };

  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const frac = t / ticks;
    const y = padT + plotH - frac * plotH;
    const value = minY + frac * (maxY - minY);
    ctx.strokeStyle = 'rgba(20, 20, 15, 0.18)';
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = '#4a4738';
    ctx.textAlign = 'right';
    ctx.fillText(formatAxis(value), padL - 8, y);
  }

  ctx.fillStyle = '#4a4738';
  ctx.textAlign = 'left';
  ctx.fillText('1', padL, padT + plotH + 16);
  if (n > 1) {
    ctx.textAlign = 'right';
    ctx.fillText(String(n), padL + plotW, padT + plotH + 16);
  }
  ctx.textAlign = 'start';

  const drawLine = (
    values: number[],
    color: string,
    width: number,
    dash: number[] | null,
  ): void => {
    const pts: { x: number; y: number }[] = [];
    values.forEach((v, i) => {
      if (Number.isFinite(v)) pts.push({ x: xFor(i), y: yFor(v) });
    });
    if (pts.length === 0) return;
    ctx.setLineDash(dash ?? []);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    pts.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  };

  const ordered = [...series].reverse();
  for (const s of ordered) {
    const selected = chartSel?.id === s.id;
    const hasVal = s.val.some((v) => Number.isFinite(v) && v > 0);
    const dim = s.kind === 'history' && !selected;
    const lossColor = s.kind === 'current' ? '#ff4d00' : selected ? '#14140f' : '#b8b3a1';
    const valColor = s.kind === 'current' ? '#2f6f9f' : selected ? '#1f4f74' : '#cfcabb';
    const width = s.kind === 'current' || selected ? 2.4 : 1.5;
    drawLine(s.loss, lossColor, width, dim ? [5, 4] : null);
    if (hasVal) drawLine(s.val, valColor, width, dim ? [2, 4] : null);
  }

  for (const s of ordered) {
    const best = s.best;
    if (!best) continue;
    const x = xFor(best.epoch - 1);
    const y = yFor(best.value);
    const strong = s.kind === 'current' || chartSel?.id === s.id;
    const r = strong ? 5.5 : 3.5;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.PI / 4);
    ctx.fillStyle = '#1f8a4c';
    ctx.fillRect(-r, -r, r * 2, r * 2);
    ctx.strokeStyle = '#14140f';
    ctx.lineWidth = strong ? 1.5 : 1;
    ctx.strokeRect(-r, -r, r * 2, r * 2);
    ctx.restore();
    if (strong) {
      ctx.fillStyle = '#1f8a4c';
      ctx.textAlign = 'left';
      ctx.fillText(
        `best e${best.epoch}`,
        Math.min(x + 9, padL + plotW - 56),
        Math.max(padT + 8, y - 10),
      );
      ctx.textAlign = 'start';
    }
  }

  const mark = activePoint();
  if (mark) {
    const e = mark.epoch;
    const x = xFor(e - 1);
    ctx.strokeStyle = 'rgba(20, 20, 15, 0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    const lv = mark.series.loss[e - 1];
    if (lv !== undefined && Number.isFinite(lv)) {
      ctx.fillStyle = '#ff4d00';
      ctx.beginPath();
      ctx.arc(x, yFor(lv), 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#14140f';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
}

function updateChartReadout(): void {
  const mark = activePoint();
  if (!mark) {
    chartReadout.textContent =
      chartSeries.length > 0
        ? 'No point selected. Use the arrow keys or tap the chart.'
        : 'No run yet.';
    return;
  }
  const { series, epoch } = mark;
  const len = Math.max(series.loss.length, series.val.length);
  const loss = series.loss[epoch - 1];
  const val = series.val[epoch - 1];
  const parts: string[] = [series.label, `epoch ${epoch}/${len}`, `train loss ${fmtLoss(loss ?? NaN)}`];
  if (val !== undefined && Number.isFinite(val) && val > 0) parts.push(`val loss ${fmtLoss(val)}`);
  const rec = series.record;
  if (rec) {
    parts.push(`lr ${rec.lr}`, `batch ${rec.batch}`, `seed ${rec.seed}`);
    parts.push(rec.kind === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano');
  }
  chartReadout.textContent = parts.join(' · ');
}

function nearestChartPoint(cx: number, cy: number): { id: string; epoch: number } | null {
  const g = chartGeom;
  if (!g) return null;
  let best: { id: string; epoch: number } | null = null;
  let bestD = 26 * 26;
  for (const s of chartSeries) {
    const len = Math.max(s.loss.length, s.val.length);
    for (let e = 1; e <= len; e++) {
      const x = g.xFor(e - 1);
      const ys: number[] = [];
      const lv = s.loss[e - 1];
      const vv = s.val[e - 1];
      if (lv !== undefined && Number.isFinite(lv)) ys.push(g.yFor(lv));
      if (vv !== undefined && Number.isFinite(vv) && vv > 0) ys.push(g.yFor(vv));
      for (const y of ys) {
        const d = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        if (d < bestD) {
          bestD = d;
          best = { id: s.id, epoch: e };
        }
      }
    }
  }
  return best;
}

function chartCanvasCoords(ev: PointerEvent | MouseEvent): { x: number; y: number } | null {
  const rect = trainChart.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return null;
  return {
    x: ((ev.clientX - rect.left) / rect.width) * trainChart.width,
    y: ((ev.clientY - rect.top) / rect.height) * trainChart.height,
  };
}

function moveChartSelection(dSeries: number, dEpoch: number): void {
  if (chartSeries.length === 0) return;
  let idx = 0;
  if (chartSel) {
    const found = chartSeries.findIndex((s) => s.id === chartSel?.id);
    if (found >= 0) idx = found;
  }
  if (dSeries !== 0) {
    idx = (idx + dSeries + chartSeries.length) % chartSeries.length;
  }
  const series = chartSeries[idx];
  if (!series) return;
  const len = Math.max(series.loss.length, series.val.length);
  if (len === 0) return;
  let epoch = chartSel?.epoch ?? series.best?.epoch ?? len;
  if (dEpoch !== 0) epoch += dEpoch;
  epoch = Math.max(1, Math.min(len, epoch));
  chartSel = { id: series.id, epoch };
  chartHover = null;
  drawLossChart();
  updateChartReadout();
  renderRunDetail();
}

function wireChartInteraction(): void {
  trainChart.addEventListener('pointermove', (ev: PointerEvent) => {
    const c = chartCanvasCoords(ev);
    if (!c) return;
    const hit = nearestChartPoint(c.x, c.y);
    if ((hit?.id ?? null) === (chartHover?.id ?? null) && (hit?.epoch ?? null) === (chartHover?.epoch ?? null)) {
      return;
    }
    chartHover = hit;
    drawLossChart();
    updateChartReadout();
  });
  trainChart.addEventListener('pointerleave', () => {
    if (!chartHover) return;
    chartHover = null;
    drawLossChart();
    updateChartReadout();
  });
  trainChart.addEventListener('click', (ev: MouseEvent) => {
    const c = chartCanvasCoords(ev);
    if (!c) return;
    const hit = nearestChartPoint(c.x, c.y);
    if (!hit) return;
    chartSel = hit;
    chartHover = null;
    drawLossChart();
    updateChartReadout();
    renderRunPanel();
  });
  trainChart.addEventListener('keydown', (ev: KeyboardEvent) => {
    if (chartSeries.length === 0) return;
    const step = ev.shiftKey ? 10 : 1;
    if (ev.key === 'ArrowRight') moveChartSelection(0, step);
    else if (ev.key === 'ArrowLeft') moveChartSelection(0, -step);
    else if (ev.key === 'ArrowDown') moveChartSelection(1, 0);
    else if (ev.key === 'ArrowUp') moveChartSelection(-1, 0);
    else if (ev.key === 'Home') moveChartSelection(0, -1e6);
    else if (ev.key === 'End') moveChartSelection(0, 1e6);
    else return;
    ev.preventDefault();
  });
}

// ---------------------------------------------------------------------------
// Run history: persistence, list, detail, tables, restore
// ---------------------------------------------------------------------------
async function persistRuns(): Promise<void> {
  try {
    await putRuns(runs);
  } catch (e) {
    showBanner(`Run history save failed: ${errorMessage(e)}`);
  }
}

async function loadRuns(): Promise<void> {
  try {
    const stored = await getRuns();
    runs = Array.isArray(stored) ? stored.filter((r) => r && typeof r.id === 'string') : [];
  } catch {
    runs = [];
  }
}

/** If a model exists that predates run history, register it as the first run. */
async function reconcileRuns(): Promise<void> {
  const model = state.model;
  if (!model) return;
  const rid = model.run_id;
  if (rid && runs.some((r) => r.id === rid)) return;
  try {
    const full = await getModel();
    if (modelKind(full) === 'ssdlite-head' && (!Array.isArray(full.loss) || full.loss.length === 0)) {
      return;
    }
    const id = rid ?? `r-${(full.created || new Date().toISOString()).replace(/[^0-9a-z]/gi, '').slice(0, 14)}`;
    if (runs.some((r) => r.id === id)) return;
    const best = bestPoint(full.loss, full.val_loss);
    const rec: RunRecord = {
      id,
      kind: modelKind(full),
      created: full.created || new Date().toISOString(),
      classes: full.classes,
      epochs: full.epochs,
      lr: full.lr,
      batch: full.batch,
      seed: full.seed,
      loss: full.loss,
      val_loss: full.val_loss,
      best_epoch: best?.epoch ?? 0,
      best_metric: best?.metric ?? 'loss',
      best_value: best?.value ?? 0,
      model: full,
    };
    runs = [rec, ...runs.filter((r) => r.id !== id)].slice(0, MAX_RUNS);
    await persistRuns();
    renderRunPanel();
  } catch {
    // No stored model to reconcile.
  }
}

function renderRunDetail(): void {
  const rec = selectedRunRecord();
  if (!rec) {
    runDetailEl.hidden = true;
    runDetailEl.replaceChildren();
    return;
  }
  runDetailEl.hidden = false;
  runDetailEl.replaceChildren();
  const inUse = state.model?.run_id === rec.id;
  const head = el('div', 'run-detail-head');
  head.append(
    el(
      'h4',
      undefined,
      `${runLabel(rec)} · ${rec.kind === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano'}`,
    ),
  );
  const actions = el('div', 'action-row');
  const loadBtn = el('button', 'primary small-btn', inUse ? 'Loaded on Detect' : 'Load this model');
  loadBtn.type = 'button';
  loadBtn.disabled = inUse || trainRunning;
  loadBtn.addEventListener('click', () => void loadRunModel(rec));
  const removeBtn = el('button', 'secondary small-btn', 'Remove run');
  removeBtn.type = 'button';
  removeBtn.disabled = trainRunning;
  removeBtn.addEventListener('click', () => void removeRun(rec.id));
  actions.append(loadBtn, removeBtn);
  head.append(actions);
  runDetailEl.append(head);
  runDetailEl.append(
    el(
      'p',
      'run-meta mono',
      `${plural(rec.classes.length, 'class', 'classes')} · ${rec.epochs} epochs · lr ${rec.lr} · batch ${rec.batch} · seed ${rec.seed}`,
    ),
  );
  const best =
    rec.best_epoch > 0
      ? `best epoch ${rec.best_epoch} (${rec.best_metric === 'val_loss' ? 'val' : 'train'} loss ${fmtLoss(rec.best_value)})`
      : 'no best point recorded';
  runDetailEl.append(
    el(
      'p',
      'muted small',
      `${best} · created ${rec.created} · classes: ${rec.classes.join(', ') || 'none'}`,
    ),
  );

  const exportRow = el('div', 'export-controls run-export');
  const formatField = el('label', 'field export-format-field');
  const formatLabel = el('span', 'field-label', 'Export run');
  const formatSelect = el('select', 'run-export-format');
  for (const [value, label] of EXPORT_FORMAT_OPTIONS) {
    const option = el('option', undefined, label);
    option.value = value;
    formatSelect.append(option);
  }
  formatField.append(formatLabel, formatSelect);
  const exportBtn = el('button', 'secondary small-btn', 'Export run');
  exportBtn.type = 'button';
  exportBtn.disabled = trainRunning;
  const exportStatus = el('span', 'status-text run-export-status');
  exportStatus.setAttribute('role', 'status');
  exportStatus.setAttribute('aria-live', 'polite');
  exportBtn.addEventListener('click', () => {
    const value = formatSelect.value;
    void handleExportRun(rec, isExportFormat(value) ? value : 'bundle', exportStatus);
  });
  exportRow.append(formatField, exportBtn, exportStatus);
  runDetailEl.append(exportRow);
}

function renderRunPanel(): void {
  runCountEl.textContent = plural(runs.length, 'run');
  runEmptyEl.hidden = runs.length > 0;
  runListEl.replaceChildren();
  for (const rec of runs) {
    const li = el('li', 'run-item');
    const swatch = el('span', `run-swatch ${rec.kind === 'ssdlite-head' ? 'is-head' : 'is-dect'}`);
    swatch.setAttribute('aria-hidden', 'true');
    const active = state.model?.run_id === rec.id;
    const btn = el(
      'button',
      'run-item-main',
      `${runLabel(rec)} · ${rec.kind === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano'} · ${rec.epochs} epochs · lr ${rec.lr} · batch ${rec.batch}${active ? ' · on Detect' : ''}`,
    );
    btn.type = 'button';
    btn.setAttribute('aria-pressed', chartSel?.id === rec.id ? 'true' : 'false');
    btn.addEventListener('click', () => {
      chartSel = { id: rec.id, epoch: rec.best_epoch > 0 ? rec.best_epoch : 1 };
      chartHover = null;
      drawLossChart();
      updateChartReadout();
      renderRunPanel();
    });
    li.append(swatch, btn);
    runListEl.append(li);
  }

  runSummaryBody.replaceChildren();
  for (const rec of runs) {
    const tr = el('tr');
    tr.append(
      el('td', undefined, runLabel(rec)),
      el('td', undefined, rec.kind === 'ssdlite-head' ? 'SSDLite head' : 'dect-nano'),
      el('td', 'num', String(rec.epochs)),
      el('td', 'num', String(rec.lr)),
      el('td', 'num', String(rec.batch)),
      el('td', 'num', String(rec.seed)),
      el('td', 'num', rec.best_epoch > 0 ? String(rec.best_epoch) : '–'),
      el('td', 'num', rec.best_epoch > 0 ? fmtLoss(rec.best_value) : '–'),
    );
    runSummaryBody.append(tr);
  }

  runPointsBody.replaceChildren();
  const rec = selectedRunRecord();
  if (rec) {
    const len = Math.max(rec.loss.length, rec.val_loss.length);
    for (let e = 1; e <= len; e++) {
      const tr = el('tr');
      const val = rec.val_loss[e - 1];
      tr.append(
        el('td', undefined, runLabel(rec)),
        el('td', 'num', String(e)),
        el('td', 'num', fmtLoss(rec.loss[e - 1] ?? NaN)),
        el('td', 'num', val !== undefined && Number.isFinite(val) && val > 0 ? fmtLoss(val) : '–'),
      );
      runPointsBody.append(tr);
    }
  }
  renderRunDetail();
}

async function loadRunModel(rec: RunRecord): Promise<void> {
  if (trainRunning) return;
  try {
    await saveModel(rec.model);
    invalidateCustomRunner();
    const fresh = await getState();
    state.model = fresh.model ?? rec.model;
    invalidateCustomRunner();
    detectModeSelect.value = 'custom';
    renderModelBadge();
    syncModeSelect();
    syncDetectButtons();
    updateTrainControls();
    drawLossChart();
    renderRunPanel();
    updateChartReadout();
    trainStatusEl.textContent = `${runLabel(rec)} loaded as the custom model`;
    if (detectImg) void runDetect();
  } catch (e) {
    showBanner(`Could not load run: ${errorMessage(e)}`);
  }
}

async function removeRun(id: string): Promise<void> {
  if (trainRunning) return;
  const rec = runs.find((r) => r.id === id);
  if (!rec) return;
  if (state.model?.run_id === id) {
    const ok = window.confirm(
      'This run is the model currently loaded on Detect. Remove the run from history anyway? The loaded model stays in use.',
    );
    if (!ok) return;
  }
  runs = runs.filter((r) => r.id !== id);
  if (chartSel?.id === id) chartSel = null;
  if (chartHover?.id === id) chartHover = null;
  await persistRuns();
  drawLossChart();
  updateChartReadout();
  renderRunPanel();
}

function newRunId(): string {
  const bytes = new Uint8Array(4);
  crypto.getRandomValues(bytes);
  return `r-${Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')}`;
}

// ---------------------------------------------------------------------------
// Train: progress, results, SSDLite head path
// ---------------------------------------------------------------------------
function renderTrainProgress(p: TrainProgress): void {
  const pct = p.epochs > 0 ? Math.min(100, (p.epoch / p.epochs) * 100) : 0;
  trainProgressBar.style.width = `${pct.toFixed(1)}%`;
  trainProgress.setAttribute('aria-valuenow', String(Math.round(pct)));
  trainProgressText.textContent = `epoch ${p.epoch} / ${p.epochs} · loss ${fmtLoss(p.loss)} · val ${fmtLoss(p.valLoss)}`;
  const elapsed = (performance.now() - trainStartTime) / 1000;
  trainElapsed.textContent = `${elapsed.toFixed(1)} s`;
  if (liveSeries) {
    liveSeries.loss = p.losses;
    liveSeries.val = p.valLosses;
  }
  drawLossChart();
  updateChartReadout();
  appendTrainLog(p);
}

function resetTrainRunUI(): void {
  trainError.hidden = true;
  trainError.textContent = '';
  trainSuccess.hidden = true;
  trainParamError.hidden = true;
  trainParamError.textContent = '';
  trainProgressWrap.hidden = false;
  trainProgressBar.style.width = '0%';
  trainProgress.setAttribute('aria-valuenow', '0');
  trainProgressText.textContent = 'starting…';
  trainElapsed.textContent = '0.0 s';
  trainStatusEl.textContent = 'training…';
  trainCancelBtn.disabled = false;
  trainStartBtn.disabled = true;
  trainDeleteModelBtn.disabled = true;
  resetTrainLog();
  liveSeries = { id: 'live', loss: [], val: [] };
  chartSel = { id: 'live', epoch: 1 };
  chartHover = null;
  drawLossChart();
  updateChartReadout();
  setTrainInputsDisabled(true);
}

function finishTrainCancelled(): void {
  trainStatusEl.textContent = 'cancelled';
  trainProgressText.textContent = 'cancelled';
  liveSeries = null;
  chartSel = null;
  drawLossChart();
  updateChartReadout();
}

async function finishTrainSuccess(
  result: TrainResult,
  params: TrainParams,
  classesSnapshot: string[],
  kind: ModelKind = 'dect-nano',
): Promise<void> {
  const nClasses = classesSnapshot.length;
  const weights = result.weights;
  const weightsB64 = encodeWeightsB64(weights);
  const runId = newRunId();
  const payload: ModelPayload = {
    kind,
    run_id: runId,
    classes: classesSnapshot,
    n_classes: nClasses,
    epochs: params.epochs,
    seed: params.seed,
    lr: params.lr,
    batch: params.batch,
    weight_count: weights.length,
    weights_b64: weightsB64,
    loss: result.loss,
    val_loss: result.valLoss,
    split: result.split,
    created: new Date().toISOString(),
  };

  trainStatusEl.textContent = 'saving model…';
  await saveModel(payload);

  state.model = payload as ModelSummary;
  invalidateCustomRunner();
  liveSeries = null;
  detectModeSelect.value = 'custom';

  const best = bestPoint(result.loss, result.valLoss);
  const rec: RunRecord = {
    id: runId,
    kind,
    created: payload.created,
    classes: classesSnapshot,
    epochs: params.epochs,
    lr: params.lr,
    batch: params.batch,
    seed: params.seed,
    loss: result.loss,
    val_loss: result.valLoss,
    best_epoch: best?.epoch ?? 0,
    best_metric: best?.metric ?? 'loss',
    best_value: best?.value ?? 0,
    model: payload,
  };
  runs = [rec, ...runs.filter((r) => r.id !== runId)].slice(0, MAX_RUNS);
  await persistRuns();
  chartSel = best ? { id: runId, epoch: best.epoch } : null;
  chartHover = null;

  renderModelBadge();
  syncModeSelect();
  updateTrainControls();
  syncDetectButtons();

  trainSuccess.hidden = false;
  const lastLoss = result.loss[result.loss.length - 1];
  const lastValLoss = result.valLoss[result.valLoss.length - 1];
  const kindLabel = kind === 'ssdlite-head' ? 'SSDLite + head' : 'dect-nano';
  trainSuccessText.textContent = `Model saved (${kindLabel}): ${nClasses} class${nClasses === 1 ? '' : 'es'} · ${params.epochs} epochs · final loss ${fmtLoss(lastLoss ?? NaN)} · val ${fmtLoss(lastValLoss ?? NaN)} · created ${payload.created}`;
  trainStatusEl.textContent = 'done';
  trainProgressBar.style.width = '100%';
  trainProgress.setAttribute('aria-valuenow', '100');
  trainProgressText.textContent = `epoch ${params.epochs} / ${params.epochs} · final loss ${fmtLoss(lastLoss ?? NaN)} · val ${fmtLoss(lastValLoss ?? NaN)}`;
  drawLossChart();
  updateChartReadout();
  renderRunPanel();
}

function iouPx(b: Box, x1: number, y1: number, x2: number, y2: number): number {
  const ix1 = Math.max(b.x1, x1);
  const iy1 = Math.max(b.y1, y1);
  const ix2 = Math.min(b.x2, x2);
  const iy2 = Math.min(b.y2, y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const areaB = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * SSDLite + head: SSDLite proposes boxes on every training image; ground-truth
 * boxes become class patches and low-overlap proposals become background
 * patches, then a softmax head is trained over those 8×8 RGB descriptors.
 */
async function trainSsdliteHead(
  images: DatasetImage[],
  classes: string[],
  params: TrainParams,
): Promise<TrainResult | null> {
  const nClasses = classes.length;
  const split = splitTrainVal(images);
  const valIds = new Set(split.val.map((i) => i.id));
  const runner = await ensureBaseRunner();
  const samples: HeadSample[] = [];
  let done = 0;
  for (const im of images) {
    if (trainCancelRequested) return null;
    done++;
    trainProgressText.textContent = `preparing SSDLite boxes for image ${done}/${images.length}…`;
    const el2 = await loadImageFromUrl(fileUrl(`state/${im.file}`));
    const rgb = imageToRgb(el2);
    const val = valIds.has(im.id);
    for (const b of im.boxes) {
      if (b.cls < 0 || b.cls >= nClasses) continue;
      samples.push({ x: boxFeatures(rgb, b.x1, b.y1, b.x2, b.y2), y: b.cls, val, imageId: im.id });
    }
    let proposals: Proposal[];
    try {
      proposals = dedupeProposals(
        (await runner.detect(el2)).map((p) => ({ score: p.score, box: p.box })),
      );
    } catch {
      proposals = [];
    }
    const w = rgb.w;
    const h = rgb.h;
    let neg = 0;
    for (const p of proposals) {
      if (neg >= 8) break;
      const x1 = p.box[1] * w;
      const y1 = p.box[0] * h;
      const x2 = p.box[3] * w;
      const y2 = p.box[2] * h;
      if (!(x2 - x1 > 4) || !(y2 - y1 > 4)) continue;
      if (im.boxes.some((b) => iouPx(b, x1, y1, x2, y2) >= 0.3)) continue;
      samples.push({
        x: boxFeatures(rgb, x1, y1, x2, y2),
        y: nClasses,
        val,
        imageId: im.id,
      });
      neg++;
    }
  }
  if (trainCancelRequested) return null;
  trainProgressText.textContent = `${samples.length} patches ready · training head…`;
  const res = await trainHead({
    samples,
    nClasses,
    params,
    onProgress: (p: TrainProgress) => {
      if (!trainCancelRequested) renderTrainProgress(p);
    },
    shouldCancel: () => trainCancelRequested,
  });
  if (trainCancelRequested) return null;
  return {
    weights: res.weights,
    loss: res.loss,
    valLoss: res.valLoss,
    split: {
      train: split.train.map((i) => i.id),
      val: split.val.map((i) => i.id),
    },
  };
}

async function startTrain(): Promise<void> {
  if (trainRunning) return;

  const parsed = readTrainParams();
  if ('error' in parsed) {
    trainParamError.textContent = parsed.error;
    trainParamError.hidden = false;
    return;
  }
  const { params } = parsed;

  if (state.classes.length < 1) {
    trainParamError.textContent = 'Add at least one class in the Dataset tab first.';
    trainParamError.hidden = false;
    return;
  }
  if (totalBoxes() < 1) {
    trainParamError.textContent = 'Annotate at least one box in the Dataset tab first.';
    trainParamError.hidden = false;
    return;
  }

  trainRunning = true;
  trainCancelRequested = false;
  trainSuccess.hidden = true;
  resetTrainRunUI();
  updateTrainControls();
  setTrainInputsDisabled(true);

  const imagesSnapshot: DatasetImage[] = state.images.map((im) => ({
    id: im.id,
    name: im.name,
    file: im.file,
    w: im.w,
    h: im.h,
    boxes: im.boxes.map((b) => ({ cls: b.cls, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 })),
  }));
  const classesSnapshot = [...state.classes];
  const kind: ModelKind = trainModelSsdlite.checked ? 'ssdlite-head' : 'dect-nano';

  trainStartTime = performance.now();
  trainElapsedTimer = window.setInterval(() => {
    trainElapsed.textContent = `${((performance.now() - trainStartTime) / 1000).toFixed(1)} s`;
  }, 250);

  try {
    if (kind === 'ssdlite-head') {
      const result = await trainSsdliteHead(imagesSnapshot, classesSnapshot, params);
      if (result === null || trainCancelRequested) finishTrainCancelled();
      else await finishTrainSuccess(result, params, classesSnapshot, 'ssdlite-head');
    } else {
      const result = await trainModel({
        images: imagesSnapshot,
        classes: classesSnapshot,
        params,
        onProgress: (p: TrainProgress) => {
          if (!trainCancelRequested) renderTrainProgress(p);
        },
        shouldCancel: () => trainCancelRequested,
      });
      if (trainCancelRequested) {
        finishTrainCancelled();
      } else {
        await finishTrainSuccess(result, params, classesSnapshot, 'dect-nano');
      }
    }
  } catch (e) {
    if (trainCancelRequested) {
      finishTrainCancelled();
    } else {
      liveSeries = null;
      drawLossChart();
      updateChartReadout();
      const msg = errorMessage(e);
      trainStatusEl.textContent = '';
      trainError.textContent = `Training failed: ${msg}`;
      trainError.hidden = false;
      showBanner(`Training failed: ${msg}`);
    }
  } finally {
    trainRunning = false;
    if (trainElapsedTimer !== null) {
      window.clearInterval(trainElapsedTimer);
      trainElapsedTimer = null;
    }
    setTrainInputsDisabled(false);
    updateTrainControls();
    syncDetectButtons();
  }
}

async function handleDeleteModel(): Promise<void> {
  if (trainRunning || state.model === null) return;
  trainDeleteModelBtn.disabled = true;
  try {
    await deleteModel();
    invalidateCustomRunner();
    const fresh = await getState();
    state.model = fresh.model;
    trainSuccess.hidden = true;
    renderModelBadge();
    syncModeSelect();
    syncDetectButtons();
    updateTrainControls();
    drawLossChart();
    updateChartReadout();
    renderRunPanel();
    trainStatusEl.textContent = state.model === null ? 'model deleted' : '';
    if (detectImg && currentMode() !== 'custom') drawPlainPreview(detectImg);
  } catch (e) {
    const msg = errorMessage(e);
    showBanner(`Delete model failed: ${msg}`);
    trainStatusEl.textContent = '';
  } finally {
    updateTrainControls();
  }
}

const EXPORT_FORMAT_OPTIONS: [ExportFormat, string][] = [
  ['bundle', 'ZIP bundle: ONNX + safetensors + JSON + README'],
  ['onnx', 'ONNX (.onnx)'],
  ['safetensors', 'Safetensors (.safetensors)'],
  ['json', 'JSON weights (.json)'],
  ['readme', 'README (.md)'],
];

function isExportFormat(value: string): value is ExportFormat {
  return EXPORT_FORMAT_OPTIONS.some(([f]) => f === value);
}

function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function exportModelFromFile(modelFile: ModelFile): ExportModel {
  const kind = modelKind(modelFile);
  const weights = decodeWeightsB64(modelFile.weights_b64, modelFile.weight_count);
  return {
    kind,
    classes: modelFile.classes,
    nClasses: modelFile.n_classes,
    weights,
    meta: {
      run_id: modelFile.run_id,
      created: modelFile.created,
      epochs: modelFile.epochs,
      lr: modelFile.lr,
      batch: modelFile.batch,
      seed: modelFile.seed,
      loss: modelFile.loss,
      val_loss: modelFile.val_loss,
    },
  };
}

function downloadModelExport(modelFile: ModelFile, format: ExportFormat): string {
  const file = buildExportFile(exportModelFromFile(modelFile), format);
  downloadBlob(new Blob([new Uint8Array(file.bytes)], { type: file.mime }), file.name);
  return `${file.name} (${fmtBytes(file.bytes.length)})`;
}

async function handleExportCurrent(format: ExportFormat): Promise<void> {
  if (trainRunning || state.model === null) return;
  const chosen: ExportFormat = isExportFormat(format) ? format : 'bundle';
  trainExportStatus.textContent = '';
  try {
    const modelFile = await getModel();
    const summary = downloadModelExport(modelFile, chosen);
    trainExportStatus.textContent = `Exported ${summary}`;
  } catch (e) {
    const msg = errorMessage(e);
    trainExportStatus.textContent = '';
    showBanner(`Export failed: ${msg}`);
  }
}

async function handleExportRun(
  rec: RunRecord,
  format: ExportFormat,
  statusEl: HTMLElement,
): Promise<void> {
  if (trainRunning) return;
  const chosen: ExportFormat = isExportFormat(format) ? format : 'bundle';
  statusEl.textContent = '';
  try {
    const summary = downloadModelExport(rec.model, chosen);
    statusEl.textContent = `Exported ${summary}`;
  } catch (e) {
    const msg = errorMessage(e);
    statusEl.textContent = '';
    showBanner(`Export failed: ${msg}`);
  }
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function handleExportDataset(): void {
  const { classes, images } = cloneDataset(state.images, state.classes);
  const blob = new Blob([JSON.stringify({ classes, images }, null, 2)], {
    type: 'application/json',
  });
  downloadBlob(blob, 'dataset.json');
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------
function wireEvents(): void {
  bannerEl.addEventListener('click', () => {
    bannerEl.hidden = true;
  });

  for (const btn of tabButtons) {
    btn.addEventListener('click', () => {
      const tab = btn.dataset['tab'];
      if (tab === 'detect' || tab === 'dataset' || tab === 'train') showTab(tab);
    });
    btn.addEventListener('keydown', (ev: KeyboardEvent) => {
      const idx = tabButtons.indexOf(btn);
      let next = -1;
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') next = (idx + 1) % tabButtons.length;
      else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp')
        next = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (ev.key === 'Home') next = 0;
      else if (ev.key === 'End') next = tabButtons.length - 1;
      if (next < 0) return;
      ev.preventDefault();
      const target = tabButtons[next];
      if (!target) return;
      const tab = target.dataset['tab'];
      if (tab === 'detect' || tab === 'dataset' || tab === 'train') {
        showTab(tab);
        target.focus();
      }
    });
  }

  document.addEventListener('keydown', (ev: KeyboardEvent) => {
    if (ev.key === 'Escape' && sourceSheetOpen) {
      ev.preventDefault();
      setSourcePanelOpen(false);
      return;
    }
    if (ev.key === 'Tab') {
      if (sourceSheetOpen) trapFocus(detectSourcePanel, ev);
      else if (editingImageId !== null && !datasetEditor.hidden) trapFocus(datasetEditor, ev);
    }
  });

  // ---- Detect ----
  detectModeSelect.addEventListener('change', () => {
    syncDetectButtons();
    if (detectImg) void runDetect();
  });

  detectConfInput.addEventListener('input', () => {
    detectConfValue.textContent = readConfidence().toFixed(2);
  });

  detectRunBtn.addEventListener('click', () => void runDetect());
  detectBenchBtn.addEventListener('click', () => void runDetectBenchmark());
  detectEditBtn.addEventListener('click', () => void openDetectImageInEditor());

  detectPickBtn.addEventListener('click', () => setSourcePanelOpen(!sourceSheetOpen));
  detectEmptySampleBtn.addEventListener('click', () => {
    void loadSampleSet().then((ok) => {
      if (ok) {
        showTab('dataset');
        views.dataset.focus();
      }
    });
  });
  detectCompareBtn.addEventListener('click', () => void runCompare());
  detectSourceClose.addEventListener('click', () => setSourcePanelOpen(false));

  detectDropzone.addEventListener('click', () => detectFileInput.click());
  detectDropzone.addEventListener('keydown', (ev: KeyboardEvent) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      detectFileInput.click();
    }
  });
  detectDropzone.addEventListener('dragover', (ev: DragEvent) => {
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = 'copy';
    detectDropzone.classList.add('dragging');
  });
  detectDropzone.addEventListener('dragleave', () => detectDropzone.classList.remove('dragging'));
  detectDropzone.addEventListener('drop', (ev: DragEvent) => {
    ev.preventDefault();
    detectDropzone.classList.remove('dragging');
    const file = ev.dataTransfer?.files.item(0) ?? null;
    if (file) void loadDetectFile(file);
  });

  detectFileInput.addEventListener('change', () => {
    const file = detectFileInput.files?.item(0) ?? null;
    detectFileInput.value = '';
    if (file) void loadDetectFile(file);
  });

  detectSampleSelect.addEventListener('change', () => {
    const idx = Number(detectSampleSelect.value);
    if (!Number.isInteger(idx) || idx < 0 || idx >= samples.length) return;
    const item = samples[idx];
    if (!item) return;
    void loadDetectSample(item);
  });

  // ---- Dataset ----
  classAddBtn.addEventListener('click', () => handleAddClass());
  classAddInput.addEventListener('keydown', (ev: KeyboardEvent) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      handleAddClass();
    }
  });

  datasetAddFiles.addEventListener('change', () => {
    const files = Array.from(datasetAddFiles.files ?? []);
    datasetAddFiles.value = '';
    if (files.length > 0) void addImageFiles(files, datasetStatus);
  });

  datasetSamplesToggle.addEventListener('click', () => {
    const open = datasetSamplesPanel.hidden;
    datasetSamplesPanel.hidden = !open;
    datasetSamplesToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) {
      renderDatasetSamplesPanel();
      void loadSamples();
    }
  });
  datasetSamplesClose.addEventListener('click', () => {
    datasetSamplesPanel.hidden = true;
    datasetSamplesToggle.setAttribute('aria-expanded', 'false');
  });

  datasetExportBtn.addEventListener('click', () => handleExportDataset());
  datasetLoadSampleBtn.addEventListener('click', () => void loadSampleSet());

  datasetImportZone.addEventListener('click', () => datasetImportFiles.click());
  datasetImportZone.addEventListener('keydown', (ev: KeyboardEvent) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      datasetImportFiles.click();
    }
  });
  datasetImportZone.addEventListener('dragover', (ev: DragEvent) => {
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = 'copy';
    datasetImportZone.classList.add('dragging');
  });
  datasetImportZone.addEventListener('dragleave', () => datasetImportZone.classList.remove('dragging'));
  datasetImportZone.addEventListener('drop', (ev: DragEvent) => {
    ev.preventDefault();
    datasetImportZone.classList.remove('dragging');
    const dropped = Array.from(ev.dataTransfer?.files ?? []);
    if (dropped.length > 0) void handleImportFiles(dropped);
  });
  datasetImportFiles.addEventListener('change', () => {
    const files = Array.from(datasetImportFiles.files ?? []);
    datasetImportFiles.value = '';
    if (files.length > 0) void handleImportFiles(files);
  });

  datasetNextTrainBtn.addEventListener('click', () => {
    showTab('train');
    views.train.focus();
  });

  // Editor
  editorBackBtn.addEventListener('click', () => closeEditor());
  editorClassSelect.addEventListener('change', () => {
    const cls = Number(editorClassSelect.value);
    if (Number.isInteger(cls) && editorHandle) editorHandle.setActiveClass(cls);
  });
  editorDeleteBtn.addEventListener('click', () => {
    editorHandle?.deleteSelected();
  });

  // ---- Train ----
  trainStartBtn.addEventListener('click', () => void startTrain());
  trainCancelBtn.addEventListener('click', () => {
    if (!trainRunning) return;
    trainCancelRequested = true;
    trainCancelBtn.disabled = true;
    trainStatusEl.textContent = 'cancelling…';
  });
  trainLoadSampleBtn.addEventListener('click', () => void loadSampleSet());
  trainCompareBtn.addEventListener('click', () => void compareOnNewImage());
  trainOpenDetectBtn.addEventListener('click', () => {
    if (state.model) {
      detectModeSelect.value = 'custom';
      detectNoModel.hidden = true;
    }
    showTab('detect');
    syncModeSelect();
    if (detectImg) void runDetect();
  });
  trainDownloadBundleBtn.addEventListener('click', () => void handleExportCurrent('bundle'));
  trainExportBtn.addEventListener('click', () => {
    const value = trainExportFormat.value;
    void handleExportCurrent(isExportFormat(value) ? value : 'bundle');
  });
  trainDeleteModelBtn.addEventListener('click', () => void handleDeleteModel());

  for (const radio of [trainModelDect, trainModelSsdlite]) {
    radio.addEventListener('change', () => syncTrainModelNote());
  }
  chartShowHistoryInput.addEventListener('change', () => {
    chartShowHistory = chartShowHistoryInput.checked;
    drawLossChart();
    updateChartReadout();
  });
  wireChartInteraction();
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
async function boot(): Promise<void> {
  renderDeviceBadges();
  try {
    await initStorage();
  } catch {
    // Storage probe failed; getState reports the real error next.
  }
  renderDetectSampleSelect();
  renderDatasetSamplesPanel();
  drawLossChart();

  try {
    state = await getState();
  } catch (e) {
    showBanner(`Failed to load state: ${errorMessage(e)}`);
    state = { classes: [], images: [], model: null };
  }
  if (!Array.isArray(state.classes)) state.classes = [];
  if (!Array.isArray(state.images)) state.images = [];
  state.model = state.model ?? null;

  renderModelBadge();
  syncModeSelect();
  refreshDatasetViews();
  syncDetectButtons();
  updateTrainControls();
  syncTrainModelNote();

  void loadSamples();

  await loadRuns();
  chartShowHistory = chartShowHistoryInput.checked;
  if (state.model?.run_id) chartSel = { id: state.model.run_id, epoch: 1 };
  void reconcileRuns().then(() => {
    if (chartSel) {
      const rec = runs.find((r) => r.id === chartSel?.id);
      if (rec && rec.best_epoch > 0) chartSel = { id: rec.id, epoch: rec.best_epoch };
    }
    drawLossChart();
    updateChartReadout();
    renderRunPanel();
  });
  drawLossChart();
  updateChartReadout();
  renderRunPanel();

  if (state.model && modelKind(state.model) === 'dect-nano') {
    detectStatus.innerHTML =
      '<span class="spinner" aria-hidden="true"></span>loading custom model…';
    void ensureCustomRunner()
      .then(() => {
        if (activeTab === 'detect') detectStatus.textContent = 'custom model ready';
      })
      .catch((e: unknown) => {
        const msg = errorMessage(e);
        if (activeTab === 'detect') {
          detectStatus.textContent = `custom model load failed: ${msg}`;
        }
        showBanner(`Custom model load failed: ${msg}`);
      });
  }
}

wireEvents();
void boot();
