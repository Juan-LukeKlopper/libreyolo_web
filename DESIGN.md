# Design

<!-- impeccable:design-schema 1 -->

## World

Proof desk: a late-night review table for annotated screens. A warm near-black desk, cream
paper text, and one committed vermilion wax-pencil accent that marks the live decision (active
tab, primary action, focus, crop marks on the canvas frame). Flat surfaces separated by 1px rules
replace stacked cards; the preview sits like a proof sheet inside a marked frame.

## Colors

| token | value | role |
|---|---|---|
| `--bg` | `#14110d` | app ground |
| `--surface` | `#1b1712` | header, bench, table head |
| `--surface-2` | `#241f18` | cards, secondary fills |
| `--inset` | `#0f0c09` | inputs, canvas beds, log |
| `--line` / `--line-strong` | `#332b21` / `#4c4132` | rules, control borders |
| `--text` / `--muted` / `--faint` | `#f2ead9` / `#b7ab93` / `#92866f` | type ramp |
| `--accent` / `--accent-strong` | `#ff5c33` / `#ff7a55` | wax pencil (primary action, active tab, focus, crop marks) |
| `--accent-ink` | `#1b0f09` | text on accent |
| `--ok` | `#93d0a5` | capability / success |
| `--danger` | `#ff9788` | destructive actions and errors |

Class colors come from `classColor(cls)` (deterministic HSL per class id) and tint chips and
boxes. Chart series: training `#ff5c33`, validation `#8fb7c9`.

## Type

System UI stack for everything (operate surface): body 14px/1.5; h2 15px/660; labels 12.5px
muted; table 13px, headers 12px; functional text floor 12px; tabular numerals on counts, loss,
latency and coordinates; monospace only for box coordinates and numeric logs.

## Layout and components

- Top bar 56px: wordmark `dect` + descriptor, text tabs with a 2px vermilion underline when
  active, capability badges right.
- Detect: control bar (detector select, confidence slider, Run, status) over a single bordered
  bench split into three columns (source | preview | detections) by vertical rules. No nested
  cards: the dropzone is an unfilled dashed area; frames are plain insets.
- Preview frame carries two vermilion crop corners (top-left, bottom-right) as its signature
  mark.
- Dataset: flat `block` sections (Classes, Dataset images, editor) separated by rules; sample
  picker and image cards use 16:9 thumbs.
- Train: inline stat strip (5 cells with dividers), fields row, progress bar, 720px loss chart,
  mono log, flat success card.
- Radius 4-5px; no glow, no glass, no shadows; hover raises border to accent.

## Motion

Quiet: 120ms border/background transitions on controls, 150ms progress width, one spinner.
Prefers-reduced-motion stops the spinner.

## Voice

Direct, terse labels; no eyebrow labels, no em dashes, no exclamation.
