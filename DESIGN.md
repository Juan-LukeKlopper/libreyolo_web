---
name: dect
description: Browser workbench for object detection: annotate, train a tiny detector in WASM, detect
colors:
  hi-vis: "#ffe24b"
  hi-vis-deep: "#f6d12a"
  ink: "#14140f"
  ink-soft: "#4a4738"
  paper: "#fcfbf4"
  paper-2: "#f1efe2"
  paper-3: "#e4e1cd"
  muted: "#6d6858"
  mark: "#ff4d00"
  stage: "#101010"
  ok: "#1c7a45"
  warn: "#9a5b00"
  danger: "#c42b1c"
typography:
  display:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "26px"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "0.01em"
  wordmark:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "40px"
    fontWeight: 800
    lineHeight: 0.78
    letterSpacing: "-0.01em"
  readout:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "22px"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "0.02em"
  body:
    fontFamily: "Barlow, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.45
  label:
    fontFamily: "Barlow, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.13em"
  mono:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "11.5px"
    fontWeight: 400
rounded:
  none: "0px"
  chip: "2px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  nav: "64px"
  dock: "72px"
components:
  button-primary:
    backgroundColor: "{colors.mark}"
    textColor: "#ffffff"
    rounded: "{rounded.none}"
    padding: "0 16px"
    height: "52px"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "0 16px"
    height: "48px"
  button-danger:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.danger}"
    rounded: "{rounded.none}"
    padding: "0 16px"
    height: "48px"
  field-select:
    backgroundColor: "{colors.hi-vis}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "0 40px 0 12px"
    height: "48px"
  tab-active:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.hi-vis}"
    rounded: "{rounded.none}"
    padding: "0 16px"
  nav-bar:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.hi-vis}"
    height: "64px"
  stage:
    backgroundColor: "{colors.stage}"
    textColor: "{colors.hi-vis}"
  class-chip:
    backgroundColor: "{colors.ink}"
    textColor: "#ffffff"
    rounded: "{rounded.chip}"
    padding: "4px 8px"
---

# Design System: dect

## Overview

**Creative North Star: "Field Mark"**

dect looks like the kit a site surveyor carries: a hi-vis vest, a roll of hazard tape, a
black marker and a pad of paper sheets. The interface is the marking language of the physical
world, applied to pixels. The shell is saturated hi-vis yellow with ink black rules and type;
the work happens on paper sheets; the photo sits on an ink stage with orange bracket marks.

The physical scene forces the palette: a phone held one-handed outdoors, in daylight, glanced
at between shots. Hi-vis yellow reads in sunlight, ink black holds contrast on paper, and the
orange mark is reserved for the one thing the user is acting on: the primary button, the
selected tab, the active slider thumb, the bounding box they just drew.

**Key Characteristics:**
- Mobile-first: three-tab bar fixed to the bottom of the phone, a dock with the primary action
  sitting just above it, and a full-screen annotation editor that owns the whole viewport.
- Flat and hard: 2–3px ink borders, no radii beyond 2px, no shadows, no glass, no glow.
- Two surfaces: hi-vis shell (navigation, dock, empty states) against paper sheets (content)
  and the ink stage (image and canvas).
- One signal orange `#ff4d00` for primary action, focus, selection and detection brackets.
- Barlow Condensed 700–800 for stencilled headings, labels and big numeric readouts; Barlow for
  UI copy; monospace only for box coordinates and log lines.

## Colors

Hi-vis yellow and ink black carry the shell; paper carries the work; one signal orange marks
the live decision.

### Primary
- **Hi-vis (`#ffe24b`)**: app ground, masthead, dock, selects, empty-state fill, hi-vis marks
  on the ink stage and readout strip.
- **Hi-vis deep (`#f6d12a`)**: reserved for pressed or selected hi-vis surfaces.
- **Signal mark (`#ff4d00`)**: primary button, focus ring, slider thumb, selected thumbnail
  ring, progress bar, training-loss series, brand tick.

### Neutral
- **Ink (`#14140f`)**: type, 2–3px rules, borders, the stage ground, the bottom tab bar, the
  readout strip.
- **Ink soft (`#4a4738`)**: secondary copy, field labels, captions on paper.
- **Paper (`#fcfbf4`)**: content sheets and controls on paper.
- **Paper 2 (`#f1efe2`)**: table headers, stat cells, sample panel fill.
- **Paper 3 (`#e4e1cd`)**: range track, progress trough.
- **Muted (`#6d6858`)**: meta text, coordinates, placeholder copy.
- **Stage (`#101010`)**: the image stage and the annotation canvas bed.

### Status
- **Ok (`#1c7a45`)**, **Warn (`#9a5b00`)**, **Danger (`#c42b1c`)**: save state, validation and
  destructive actions only. On the ink stage, status text switches to hi-vis.

Class colors come from `classColor(cls)` (deterministic HSL per class id, 72% / 55%) and are
used unchanged for chips and canvas boxes. Chart validation series is `#2f6f9f`.

## Typography

**Display / Labels / Body:** Barlow Condensed 700–800 sets every heading, button, tab and big
readout, at a stencil-like tight line height. Barlow 400–700 carries body copy, labels and
inputs. Monospace is reserved for box coordinates and the training log.

### Hierarchy
- **Wordmark** (800, 40px, 0.78 line-height, lowercase): `dect` with a 9px orange square tick.
- **Screen title / h2** (800, 26px, uppercase, 0.01em): block headings, block uppercase.
- **Readout** (700, 22px, uppercase, tabular numerals): latency and detection count on the ink
  strip, stat values at 34px.
- **Button** (800, 21–26px, uppercase, 0.03em): primary and secondary actions.
- **Field label** (700, 11px, uppercase, 0.13em): above selects, sliders and inputs.
- **Body** (400, 15px, 1.45): descriptions, notes, empty-state copy.
- **Small / meta** (12.5px); **coordinates** (mono, 11.5px). Nothing functional sits below
  11px.

## Layout

Mobile is the default layout. The tab bar is `position: fixed` at the bottom (64px plus the
safe-area inset); the Detect dock (72px) sits directly above it; the app main pads for both.
Everything else is a single column of full-bleed bands separated by 2–3px ink rules.

- Detect: stage (ink, canvas capped at `46dvh`) → readout strip → meta line → results list →
  detector and confidence fields. The photo source lives in a bottom sheet opened by the
  `Pick a photo` button in the dock.
- Editor: a fixed full-screen ink surface with a hi-vis top bar, the canvas fitted to the
  viewport, and a class select plus `Delete box` at the bottom.
- From 900px: the tab bar returns to the masthead, Detect becomes a three-column bench
  (source 280px | stage and controls | results 320px) on paper inside a 3px ink frame,
  and Dataset and Train cap at 1040px.
- Spacing rhythm: 16px page padding, 12px between fields, 8px between controls, 20–24px
  inside desktop blocks. Touch targets never drop below 44px on phones.

## Elevation & Depth

No shadows anywhere. Depth comes from three flat grounds (hi-vis shell, paper sheet, ink
stage), each separated by a 2–3px ink rule. The only overlay is the mobile source sheet and the
full-screen editor, both signalled by a 3px ink top border rather than a shadow.

## Shapes

Square corners everywhere (`0px`); only class chips use a 2px radius. Buttons, selects,
inputs, cards, thumbnails and the progress bar are hard rectangles. The photo stage carries a
hazard-tape band (an authored diagonal SVG tile, 16×8px) along its top edge; the empty state
uses a dashed 2px ink border; nothing else is decorative.

## Components

**Buttons.** Stencil caps in Barlow Condensed 800. Primary is orange with a 2px ink border and
white text, 52px min height; secondary is paper with ink border; danger is paper with a red
border and red text. All press with a 1px downward shift, never a shadow. Disabled states drop
to 40% opacity.

**Tabs.** Bottom bar on phones: ink ground, hi-vis icon and label, active tab inverts to hi-vis
ground with ink text. Desktop: boxed tabs in the masthead with the same inversion.

**Fields.** 11px uppercase label above a 48px control. Selects are hi-vis with an ink chevron;
the confidence slider is a paper-3 track with a 30×38px orange thumb and a 28px condensed
readout. Inputs on paper are 16px text (no iOS zoom).

**Detection list.** Mobile rows are a grid: class chip left, 26px condensed confidence right,
monospace coordinates beneath. Desktop falls back to a real table with a paper-2 header row.

**Stage and readout.** The ink stage holds the image with orange class boxes drawn by the
detector; below it an ink strip prints the latency and detection count in condensed caps,
followed by a paper meta line with the image name and `Edit boxes`.

**Dock.** Fixed above the tab bar: `Pick a photo` (paper) and `Run` (orange), each 52px, in
hi-vis with a 3px ink top border.

**Source sheet.** A bottom sheet with a dashed `Choose a photo` dropzone, a 3-column sample
grid and a 3-column dataset grid; tapping an image loads it and closes the sheet.

**Editor.** Full-screen on phones: hi-vis top bar with `Back`, the image title and save state;
ink canvas stage with 8 white square handles scaled to the CSS pixel; bottom bar with the class
select and a red-outlined `Delete box`; coordinates print in monospace under the bar.

**Dataset cards.** Two columns on phones: 4:3 thumbnail, name, box count and dimensions, class
chips, and `Edit` / `Delete` buttons at 44px. The classes block sits below the images and uses
44px chips with a dedicated delete target.

**Train.** The model picker lists LibreYOLO + trained head (default) and SSDLite + trained head;
the experimental from-scratch dect-nano option sits in a collapsed dashed `<details>` summary so
the default path stays two taps away. Five stat cells (condensed values over uppercase labels), four parameter fields in
a 2-column grid, a full-width orange `Train model` button, a hazard-free orange progress bar,
a light loss chart (orange training, blue validation) and a hi-vis success card.

## Accessibility

- **Landmarks and headings:** a skip link first in the tab order (`#app-main`), one `h1`
  (`dect`), an `h2` per screen (a screen-reader-only `Detect` heading opens the detect
  panel), and `h2` per block.
- **Keyboard:** the tab bar is an ARIA tablist with roving tabindex and arrow/Home/End keys;
  the photo sheet and the annotation editor are modal dialogs that set the background
  `inert`, trap Tab, close on Escape (sheet) and restore focus to the control that opened
  them. The canvas is a keyboard-operable annotation surface: `N` adds a box, `[`/`]` select,
  arrows move, `Alt`+arrows resize, `Delete` removes, `Esc` deselects; the box list below it
  offers the same select/delete actions as buttons.
- **Names and state:** every control has an accessible name that contains its visible text;
  class chips pick ink or white text by luminance (`classChipColors`) so every chip and
  canvas label stays at 4.5:1; the preview canvas carries a live description
  ("Detection preview of beach.jpg · 17 detections"); async state (detection latency,
  training status/success, editor coordinates/save state, alerts) are live regions.
- **Focus:** `:focus-visible` is a 3px ink ring on light surfaces and a 3px hi-vis ring inside
  the ink editor and on the dark tab bar.
- **Motion and targets:** `prefers-reduced-motion` stops transitions and the spinner; touch
  targets stay at 44px or taller.

## Do's and Don'ts

### Do:
- **Do** keep the shell hi-vis and the work on paper. That contrast is the system.
- **Do** reserve `#ff4d00` for the live decision: primary action, focus, selection, marks.
- **Do** keep every touch target at 44px or taller on phones and every functional label at
  11px or larger.
- **Do** use Barlow Condensed for anything that reads as a stencil or a readout, Barlow for
  prose and controls.
- **Do** separate bands with 2–3px ink rules instead of cards, shadows or gaps.
- **Do** keep a keyboard path for every pointer action and announce async state in a live
  region.

### Don't:
- **Don't** add dark-mode chrome beyond the ink stage.
- **Don't** round corners, add shadows, glows, glass or gradient text.
- **Don't** put hover-only affordances on controls that matter on touch.
- **Don't** use monospace outside coordinates, logs and code.
- **Don't** let anything overflow horizontally: long tokens wrap (`overflow-wrap: anywhere`)
  and the mobile viewport must keep `scrollWidth === innerWidth`.
