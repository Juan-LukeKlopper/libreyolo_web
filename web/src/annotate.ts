import { classColor } from './detection';
import type { Box } from './types';

export interface EditorOptions {
  classes: string[];
  onSave: (boxes: Box[]) => void;
  onSelect?: (box: Box | null) => void;
  onStatus?: (text: string) => void;
}

export interface EditorHandle {
  setClasses(c: string[]): void;
  setBoxes(b: Box[]): void;
  getBoxes(): Box[];
  destroy(): void;
  setActiveClass(cls: number): void;
  deleteSelected(): void;
  selectBox(index: number): void;
}

type HandleId = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';

interface DragNew {
  kind: 'new';
  startX: number;
  startY: number;
  curX: number;
  curY: number;
  prevSelected: number;
}

interface DragMove {
  kind: 'move';
  index: number;
  startBox: Box;
  startPX: number;
  startPY: number;
  cur: Box;
}

interface DragResize {
  kind: 'resize';
  index: number;
  handle: HandleId;
  startBox: Box;
  startPX: number;
  startPY: number;
  cur: Box;
}

type DragState = DragNew | DragMove | DragResize | null;

const MAX_CANVAS_WIDTH = 960;
const HANDLE_HIT_PX = 9;
const HANDLE_DRAW_HALF = 4;
const MIN_BOX_PX = 2;
const INK = '#1b0f09';

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.min(hi, Math.max(lo, v));
}

function cloneBox(b: Box): Box {
  return { cls: b.cls, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 };
}

function sameBox(a: Box, b: Box): boolean {
  return a.cls === b.cls && a.x1 === b.x1 && a.y1 === b.y1 && a.x2 === b.x2 && a.y2 === b.y2;
}

/**
 * Canvas overlay annotation editor.
 *
 * - drag on empty space: draw a new box (using the active class)
 * - click a box: select it (then drag inside it to move)
 * - drag a handle of the selected box: resize (8 handles: corners + edges)
 * - Delete / Backspace: delete selected box
 * - Esc: cancel the current drag (or clear selection)
 *
 * Boxes are stored in original image pixel coordinates; the canvas is fitted to
 * at most ~960 px wide and coordinates are mapped back and forth.
 */
export function openEditor(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  initial: Box[],
  opts: EditorOptions,
): EditorHandle {
  const ctx = canvas.getContext('2d');
  const imgW = Math.max(1, img.naturalWidth || img.width || 1);
  const imgH = Math.max(1, img.naturalHeight || img.height || 1);
  const fitScale = Math.min(1, MAX_CANVAS_WIDTH / imgW);
  const canvasW = Math.max(1, Math.round(imgW * fitScale));
  const canvasH = Math.max(1, Math.round(imgH * fitScale));
  const kX = canvasW / imgW;
  const kY = canvasH / imgH;

  canvas.width = canvasW;
  canvas.height = canvasH;
  if (canvas.style.cursor !== 'crosshair') canvas.style.cursor = 'crosshair';

  let classes: string[] = [...opts.classes];
  let boxes: Box[] = initial.map(cloneBox);
  let selected = -1;
  let activeClass = 0;
  let drag: DragState = null;
  let activePointerId: number | null = null;
  let destroyed = false;

  // ---- helpers ------------------------------------------------------------
  function clampClass(c: number): number {
    if (classes.length === 0) return 0;
    if (!Number.isFinite(c)) return 0;
    return Math.min(classes.length - 1, Math.max(0, Math.round(c)));
  }

  function className(cls: number): string {
    return classes[cls] ?? `class ${cls}`;
  }

  function selectedBox(): Box | null {
    if (selected < 0 || selected >= boxes.length) return null;
    return boxes[selected] ?? null;
  }

  function boxSummary(b: Box): string {
    const x1 = Math.round(b.x1);
    const y1 = Math.round(b.y1);
    const x2 = Math.round(b.x2);
    const y2 = Math.round(b.y2);
    return `${x1},${y1} → ${x2},${y2} (${Math.max(0, x2 - x1)}×${Math.max(0, y2 - y1)})`;
  }

  function dragBoxOf(d: DragState): Box | null {
    if (!d) return null;
    if (d.kind === 'new') {
      return {
        cls: clampClass(activeClass),
        x1: Math.min(d.startX, d.curX),
        y1: Math.min(d.startY, d.curY),
        x2: Math.max(d.startX, d.curX),
        y2: Math.max(d.startY, d.curY),
      };
    }
    return d.cur;
  }

  function emitStatus(): void {
    let text = 'no selection';
    if (drag) {
      const b = dragBoxOf(drag);
      const verb = drag.kind === 'new' ? 'drawing' : drag.kind === 'move' ? 'moving' : 'resizing';
      if (b) text = `${verb} [${boxSummary(b)}]`;
    } else {
      const b = selectedBox();
      if (b) text = `selected [${boxSummary(b)}]`;
    }
    opts.onStatus?.(text);
  }

  function emitSelection(): void {
    const b = selectedBox();
    opts.onSelect?.(b ? cloneBox(b) : null);
  }

  /** CSS px per canvas px (canvas is CSS-scaled to fit the column). */
  function cssScale(): number {
    const rect = canvas.getBoundingClientRect();
    const rw = rect.width || 1;
    return rw / Math.max(1, canvasW);
  }

  function eventCanvas(ev: PointerEvent): { x: number; y: number } {
    const rect = canvas.getBoundingClientRect();
    const rw = rect.width || 1;
    const rh = rect.height || 1;
    return {
      x: ((ev.clientX - rect.left) / rw) * canvasW,
      y: ((ev.clientY - rect.top) / rh) * canvasH,
    };
  }

  function canvasToImage(p: { x: number; y: number }): { x: number; y: number } {
    return {
      x: clamp(p.x / kX, 0, imgW),
      y: clamp(p.y / kY, 0, imgH),
    };
  }

  function roundBox(b: Box): Box {
    const rx1 = Math.round(clamp(b.x1, 0, imgW));
    const rx2 = Math.round(clamp(b.x2, 0, imgW));
    const ry1 = Math.round(clamp(b.y1, 0, imgH));
    const ry2 = Math.round(clamp(b.y2, 0, imgH));
    return {
      cls: b.cls,
      x1: Math.min(rx1, rx2),
      y1: Math.min(ry1, ry2),
      x2: Math.max(rx1, rx2),
      y2: Math.max(ry1, ry2),
    };
  }

  function handlePoints(b: Box): { id: HandleId; x: number; y: number }[] {
    const mx = (b.x1 + b.x2) / 2;
    const my = (b.y1 + b.y2) / 2;
    return [
      { id: 'nw', x: b.x1, y: b.y1 },
      { id: 'n', x: mx, y: b.y1 },
      { id: 'ne', x: b.x2, y: b.y1 },
      { id: 'e', x: b.x2, y: my },
      { id: 'se', x: b.x2, y: b.y2 },
      { id: 's', x: mx, y: b.y2 },
      { id: 'sw', x: b.x1, y: b.y2 },
      { id: 'w', x: b.x1, y: my },
    ];
  }

  function hitHandle(cp: { x: number; y: number }, touch: boolean): HandleId | null {
    const sb = selectedBox();
    if (!sb) return null;
    const radius = Math.max(HANDLE_HIT_PX, (touch ? 26 : 10) / Math.max(cssScale(), 0.05));
    for (const hp of handlePoints(sb)) {
      const hx = hp.x * kX;
      const hy = hp.y * kY;
      if (Math.abs(cp.x - hx) <= radius && Math.abs(cp.y - hy) <= radius) {
        return hp.id;
      }
    }
    return null;
  }

  function inBox(cp: { x: number; y: number }, b: Box, tol: number): boolean {
    const x = b.x1 * kX;
    const y = b.y1 * kY;
    const w = (b.x2 - b.x1) * kX;
    const h = (b.y2 - b.y1) * kY;
    return cp.x >= x - tol && cp.x <= x + w + tol && cp.y >= y - tol && cp.y <= y + h + tol;
  }

  function hitBox(cp: { x: number; y: number }, touch: boolean): number {
    const tol = touch ? 8 / Math.max(cssScale(), 0.05) : 2;
    // The selected box is painted last (on top), so prefer it for hit testing.
    const sb = selectedBox();
    if (sb && inBox(cp, sb, tol)) return selected;
    for (let i = boxes.length - 1; i >= 0; i--) {
      if (i === selected) continue;
      const b = boxes[i];
      if (!b) continue;
      if (inBox(cp, b, tol)) return i;
    }
    return -1;
  }

  function moveBox(start: Box, dx: number, dy: number): Box {
    const w = start.x2 - start.x1;
    const h = start.y2 - start.y1;
    const x1 = clamp(start.x1 + dx, 0, Math.max(0, imgW - w));
    const y1 = clamp(start.y1 + dy, 0, Math.max(0, imgH - h));
    return { cls: start.cls, x1, y1, x2: x1 + w, y2: y1 + h };
  }

  function resizeBox(start: Box, handle: HandleId, ip: { x: number; y: number }): Box {
    let x1 = start.x1;
    let y1 = start.y1;
    let x2 = start.x2;
    let y2 = start.y2;
    if (handle === 'nw' || handle === 'w' || handle === 'sw') x1 = ip.x;
    if (handle === 'ne' || handle === 'e' || handle === 'se') x2 = ip.x;
    if (handle === 'nw' || handle === 'n' || handle === 'ne') y1 = ip.y;
    if (handle === 'sw' || handle === 's' || handle === 'se') y2 = ip.y;
    return {
      cls: start.cls,
      x1: Math.min(x1, x2),
      y1: Math.min(y1, y2),
      x2: Math.max(x1, x2),
      y2: Math.max(y1, y2),
    };
  }

  // ---- drawing --------------------------------------------------------------
  function drawBox(b: Box, isSelected: boolean, showHandles: boolean, dashed = false): void {
    if (!ctx) return;
    const x = b.x1 * kX;
    const y = b.y1 * kY;
    const w = Math.max(1, (b.x2 - b.x1) * kX);
    const h = Math.max(1, (b.y2 - b.y1) * kY);
    const color = classColor(b.cls);

    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = isSelected ? 0.2 : 0.1;
    ctx.fillRect(x, y, w, h);
    ctx.globalAlpha = 1;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.lineWidth = isSelected ? 3 : 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);

    // Class label (scaled so it stays ~12 CSS px on phones)
    const cs = cssScale();
    const fpx = clamp(Math.round(12 / Math.max(cs, 0.1)), 12, 42);
    const label = className(b.cls);
    ctx.font = `600 ${fpx}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
    const textW = ctx.measureText(label).width;
    const padX = Math.round(fpx * 0.4);
    const labelH = Math.round(fpx * 1.4);
    const lx = clamp(x, 0, Math.max(0, canvasW - textW - padX * 2));
    const ly = y - labelH >= 0 ? y - labelH : y;
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, textW + padX * 2, labelH);
    ctx.fillStyle = INK;
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(label, lx + padX, ly + Math.round(fpx * 0.98));

    if (showHandles) {
      const half = clamp(Math.round(HANDLE_DRAW_HALF / Math.max(cs, 0.1)), HANDLE_DRAW_HALF, 12);
      for (const hp of handlePoints(b)) {
        const hx = hp.x * kX;
        const hy = hp.y * kY;
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.fillRect(hx - half, hy - half, half * 2, half * 2);
        ctx.strokeRect(hx - half, hy - half, half * 2, half * 2);
      }
    }
    ctx.restore();
  }

  function drawCoordsOverlay(text: string): void {
    if (!ctx) return;
    ctx.save();
    const cs = cssScale();
    const fpx = clamp(Math.round(12 / Math.max(cs, 0.1)), 12, 32);
    ctx.font = `600 ${fpx}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
    const tw = ctx.measureText(text).width;
    const padX = Math.round(fpx * 0.5);
    const boxW = tw + padX * 2;
    const boxH = Math.round(fpx * 1.6);
    const inset = Math.round(8 / Math.max(cs, 0.1));
    const x = inset;
    const y = Math.max(4, canvasH - boxH - inset);
    ctx.fillStyle = 'rgb(15 12 9 / 0.88)';
    ctx.fillRect(x, y, boxW, boxH);
    ctx.strokeStyle = '#4c4132';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, boxW - 1, boxH - 1);
    ctx.fillStyle = '#f2ead9';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(text, x + padX, y + Math.round(fpx * 1.08));
    ctx.restore();
  }

  function render(): void {
    if (!ctx) return;
    ctx.clearRect(0, 0, canvasW, canvasH);
    ctx.drawImage(img, 0, 0, canvasW, canvasH);

    const editDrag = drag && drag.kind !== 'new' ? drag : null;
    const currentSelected = editDrag ? editDrag.index : selected;

    const order: number[] = [];
    for (let i = 0; i < boxes.length; i++) {
      if (i !== currentSelected) order.push(i);
    }
    if (currentSelected >= 0 && currentSelected < boxes.length) order.push(currentSelected);

    for (const i of order) {
      const stored = boxes[i];
      if (!stored) continue;
      const isSelected = i === currentSelected;
      const b = editDrag && editDrag.index === i ? editDrag.cur : stored;
      drawBox(b, isSelected, isSelected);
    }

    if (drag && drag.kind === 'new') {
      const preview = dragBoxOf(drag);
      if (preview) drawBox(preview, true, false, true);
    }

    if (drag) {
      const b = dragBoxOf(drag);
      if (b) drawCoordsOverlay(`[${boxSummary(b)}]`);
    }
  }

  // ---- mutations / selection ----------------------------------------------
  function commit(): void {
    opts.onSave(boxes.map(cloneBox));
    emitStatus();
  }

  function setSelected(index: number): void {
    const next = index >= 0 && index < boxes.length ? index : -1;
    if (next === selected) return;
    selected = next;
    const b = selectedBox();
    if (b) activeClass = clampClass(b.cls);
    emitSelection();
    emitStatus();
  }

  function createBoxAtCenter(): void {
    const w = Math.max(MIN_BOX_PX * 4, Math.round(imgW * 0.22));
    const h = Math.max(MIN_BOX_PX * 4, Math.round(imgH * 0.22));
    const x1 = Math.round((imgW - w) / 2);
    const y1 = Math.round((imgH - h) / 2);
    const nb: Box = { cls: clampClass(activeClass), x1, y1, x2: x1 + w, y2: y1 + h };
    boxes.push(nb);
    selected = boxes.length - 1;
    emitSelection();
    commit();
    render();
  }

  function nudgeSelected(dx: number, dy: number, resize: boolean): void {
    const b = selectedBox();
    if (!b) return;
    const next = cloneBox(b);
    if (resize) {
      next.x2 = clamp(next.x2 + dx, next.x1 + MIN_BOX_PX, imgW);
      next.y2 = clamp(next.y2 + dy, next.y1 + MIN_BOX_PX, imgH);
    } else {
      const w = next.x2 - next.x1;
      const h = next.y2 - next.y1;
      const nx1 = clamp(next.x1 + dx, 0, Math.max(0, imgW - w));
      const ny1 = clamp(next.y1 + dy, 0, Math.max(0, imgH - h));
      next.x1 = nx1;
      next.y1 = ny1;
      next.x2 = nx1 + w;
      next.y2 = ny1 + h;
    }
    boxes[selected] = roundBox(next);
    emitSelection();
    commit();
    render();
  }

  function cycleSelection(dir: number): void {
    if (boxes.length === 0) return;
    const next = selected < 0 ? (dir > 0 ? 0 : boxes.length - 1) : (selected + dir + boxes.length) % boxes.length;
    setSelected(next);
    render();
  }

  function deleteSelected(): void {
    if (selected < 0 || selected >= boxes.length) return;
    drag = null;
    activePointerId = null;
    canvas.style.cursor = 'crosshair';
    boxes.splice(selected, 1);
    selected = -1;
    emitSelection();
    commit();
    render();
  }

  function cancelDrag(): void {
    if (!drag) return;
    const wasNew = drag.kind === 'new';
    const prev = drag.kind === 'new' ? drag.prevSelected : drag.index;
    drag = null;
    activePointerId = null;
    canvas.style.cursor = 'crosshair';
    if (wasNew) {
      selected = prev >= 0 && prev < boxes.length ? prev : -1;
      const b = selectedBox();
      if (b) activeClass = clampClass(b.cls);
      emitSelection();
    }
    emitStatus();
    render();
  }

  // ---- pointer handling -----------------------------------------------------
  function onPointerDown(ev: PointerEvent): void {
    if (destroyed) return;
    if (ev.pointerType === 'mouse' && ev.button !== 0) return;
    if (drag) return;
    const touch = ev.pointerType === 'touch' || ev.pointerType === 'pen';
    const cp = eventCanvas(ev);
    const ip = canvasToImage(cp);
    ev.preventDefault();
    try {
      canvas.setPointerCapture(ev.pointerId);
    } catch {
      // Pointer capture is best-effort (window listeners still track the drag).
    }

    // 1. Resize handle of the currently selected box
    const handle = hitHandle(cp, touch);
    if (handle !== null && selected >= 0) {
      const sb = boxes[selected];
      if (sb) {
        drag = {
          kind: 'resize',
          index: selected,
          handle,
          startBox: cloneBox(sb),
          startPX: cp.x,
          startPY: cp.y,
          cur: cloneBox(sb),
        };
        activePointerId = ev.pointerId;
        canvas.style.cursor = 'nwse-resize';
        emitStatus();
        render();
        return;
      }
    }

    // 2. Existing box → select and start moving
    const hit = hitBox(cp, touch);
    if (hit >= 0) {
      const b = boxes[hit];
      if (!b) return;
      if (selected !== hit) setSelected(hit);
      drag = {
        kind: 'move',
        index: hit,
        startBox: cloneBox(b),
        startPX: ip.x,
        startPY: ip.y,
        cur: cloneBox(b),
      };
      activePointerId = ev.pointerId;
      canvas.style.cursor = 'move';
      emitStatus();
      render();
      return;
    }

    // 3. Empty space → start drawing a new box
    const prevSelected = selected;
    selected = -1;
    emitSelection();
    drag = {
      kind: 'new',
      startX: ip.x,
      startY: ip.y,
      curX: ip.x,
      curY: ip.y,
      prevSelected,
    };
    activePointerId = ev.pointerId;
    canvas.style.cursor = 'crosshair';
    emitStatus();
    render();
  }

  function onPointerMove(ev: PointerEvent): void {
    if (destroyed || !drag || ev.pointerId !== activePointerId) return;
    ev.preventDefault();
    const cp = eventCanvas(ev);
    const ip = canvasToImage(cp);

    if (drag.kind === 'new') {
      drag.curX = ip.x;
      drag.curY = ip.y;
    } else if (drag.kind === 'move') {
      drag.cur = moveBox(drag.startBox, ip.x - drag.startPX, ip.y - drag.startPY);
    } else {
      drag.cur = resizeBox(drag.startBox, drag.handle, ip);
    }
    emitStatus();
    render();
  }

  function onPointerUp(ev: PointerEvent): void {
    if (destroyed || !drag || ev.pointerId !== activePointerId) return;
    const d = drag;
    drag = null;
    activePointerId = null;
    canvas.style.cursor = 'crosshair';
    ev.preventDefault();

    if (d.kind === 'new') {
      const r = dragBoxOf(d);
      const rounded = r ? roundBox(r) : null;
      if (
        rounded &&
        rounded.x2 - rounded.x1 >= MIN_BOX_PX &&
        rounded.y2 - rounded.y1 >= MIN_BOX_PX
      ) {
        const nb: Box = { ...rounded, cls: clampClass(activeClass) };
        boxes.push(nb);
        selected = boxes.length - 1;
        emitSelection();
        commit();
      } else {
        // Too small to be a box (a click on empty space), or no class exists yet.
        emitStatus();
      }
      render();
      return;
    }

    const moved = !sameBox(d.cur, d.startBox);
    const cur = roundBox(d.cur);
    if (moved && cur.x2 - cur.x1 >= MIN_BOX_PX && cur.y2 - cur.y1 >= MIN_BOX_PX) {
      boxes[d.index] = cur;
      selected = d.index;
      emitSelection();
      commit();
    } else {
      selected = d.index;
      emitStatus();
    }
    render();
  }

  function onPointerCancel(ev: PointerEvent): void {
    if (!drag || ev.pointerId !== activePointerId) return;
    cancelDrag();
  }

  function onKeyDown(ev: KeyboardEvent): void {
    if (destroyed) return;
    // Ignore shortcuts while the editor is hidden or while typing in a control.
    if (!canvas.isConnected || canvas.offsetParent === null) return;
    const target = ev.target;
    if (target instanceof HTMLElement) {
      if (target.isContentEditable) return;
      const tag = target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    }

    if (ev.key === 'Escape') {
      if (drag) {
        cancelDrag();
        ev.preventDefault();
      } else if (selected >= 0) {
        setSelected(-1);
        render();
        ev.preventDefault();
      }
      return;
    }

    if (ev.key === 'Delete' || ev.key === 'Backspace') {
      if (selected >= 0) {
        deleteSelected();
        ev.preventDefault();
      }
      return;
    }

    if (ev.key === 'n' || ev.key === 'N') {
      createBoxAtCenter();
      ev.preventDefault();
      return;
    }

    if (ev.key === '[' || ev.key === ']') {
      cycleSelection(ev.key === ']' ? 1 : -1);
      ev.preventDefault();
      return;
    }

    if (
      ev.key === 'ArrowLeft' ||
      ev.key === 'ArrowRight' ||
      ev.key === 'ArrowUp' ||
      ev.key === 'ArrowDown'
    ) {
      if (selected < 0) return;
      const step = ev.shiftKey ? 10 : 2;
      const dx = ev.key === 'ArrowLeft' ? -step : ev.key === 'ArrowRight' ? step : 0;
      const dy = ev.key === 'ArrowUp' ? -step : ev.key === 'ArrowDown' ? step : 0;
      nudgeSelected(dx, dy, ev.altKey);
      ev.preventDefault();
    }
  }

  canvas.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  window.addEventListener('pointercancel', onPointerCancel);
  window.addEventListener('keydown', onKeyDown);

  // ---- public handle --------------------------------------------------------
  function setClasses(c: string[]): void {
    classes = [...c];
    activeClass = clampClass(activeClass);
    render();
    emitStatus();
  }

  function setBoxes(b: Box[]): void {
    boxes = b.map(cloneBox);
    selected = -1;
    drag = null;
    activePointerId = null;
    canvas.style.cursor = 'crosshair';
    emitSelection();
    emitStatus();
    render();
  }

  function getBoxes(): Box[] {
    return boxes.map(cloneBox);
  }

  function setActiveClass(cls: number): void {
    const next = clampClass(cls);
    const changed = next !== activeClass;
    activeClass = next;
    const b = selectedBox();
    if (b && b.cls !== next) {
      boxes[selected] = { ...cloneBox(b), cls: next };
      commit();
      render();
      return;
    }
    if (changed) emitStatus();
  }

  function destroy(): void {
    if (destroyed) return;
    destroyed = true;
    drag = null;
    activePointerId = null;
    canvas.style.cursor = '';
    canvas.removeEventListener('pointerdown', onPointerDown);
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp);
    window.removeEventListener('pointercancel', onPointerCancel);
    window.removeEventListener('keydown', onKeyDown);
  }

  // Initial paint
  emitStatus();
  render();

  function selectBox(index: number): void {
    setSelected(index);
    render();
  }

  return {
    setClasses,
    setBoxes,
    getBoxes,
    destroy,
    setActiveClass,
    deleteSelected,
    selectBox,
  };
}
