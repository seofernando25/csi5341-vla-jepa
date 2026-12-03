---
name: video-director
description: Direct, audit, and iterate on the WebGL2 presentation film (video/site/). Use whenever editing scenes, typography, camera paths, or lighting, or when reviewing rendered frames for projector legibility, clipping, z-fighting, or narrative pacing.
---

# Video Director & Visual Auditor

Review rendered pixels, never code alone. Every edit to `video/site/` must pass static typography checks, visual screenshot verification at both 16:9 and narrow/4:3 projector ratios, and live Mutagen auto-sync.

## 1. Aesthetic & Typography Standards

- **Borderless Apple-keynote typography**: Do **not** wrap scene callouts or opening titles in opaque cards, paper rectangles, or thick colored side borders. Render luminous off-white (`#faf7f0`) display text (`Space Grotesk` 700) with a soft dark drop-shadow halo over a rich, dark spotlight-lit studio background (`#252d30` pegboard, low ambient fill, warm key sun, strong vignette).
- **Keyword-only copy**: Voice narration carries the explanation. On-screen text is strictly short keywords and numbers (`VISION 0.41B`, `8-BIT`, `81/100`, `20/100 CLIFF`, `~1 GB -80%`, `AT PEAK CAUGHT`). Never write full-sentence subtitles on callouts (enforced at `<= 3` words by `video/tools/audit_text.py`).
- **Banned characters**: Zero emojis (use crisp monochrome inline SVG for UI icons). Zero middle dots (`·`, U+00B7 — use `/` or space). Zero Unicode minus (`−`, U+2212) in stencil/mono text (use ASCII `-`).
- **Font loading**: Google Fonts (`Space Grotesk`, `IBM Plex Mono`, `Barlow Condensed`) are loaded in `index.html` and `shot.html` and awaited via `document.fonts.ready` before any WebGL canvas texture is generated.
- **High-resolution canvas textures**: Default `textCanvas` size is `160px`; LCD displays (`kitchenScale`) render at `512x192` in `IBM Plex Mono` with the label integrated into the bezel rather than faint floor text.

## 2. WebGL2 Rendering & Geometry Invariants

| Invariant | Rule | Failure prevented |
|---|---|---|
| Cutting mat top | `y = 0.006` (`workshop.js`) | Never place props, box floors, envelopes, or bars at `y <= 0.006`. Rest items at `y >= 0.008` (trays/bars) or `y >= 0.012` (boxes/towers). |
| Post-FX overlay pass | `node.overlay = true` (`node.js`, `gl.js`) | Renders callouts, leader lines, and graph curves **after** `post.finish()` with `gl.clear(gl.DEPTH_BUFFER_BIT)` — prevents cutting-mat clipping and DOF blur. |
| Zero-scale guard | Never pass `0` scale to a drawn mesh | `inverse(mat3(M))` on singular matrices produces `NaN` normals and solid black squares in bloom (`gl.js` guards this in `draw()`, and scenes should gate `.visible`). |
| Responsive framing | Preserve 16:9 horizontal FOV when `aspect < 16/9` (`gl.js`) | Full-bleed edge-to-edge scaling on 4:3 projectors and split-screen monitors with **zero black bars** and **zero horizontal cropping**. |
| Large grids (`a3b`) | `workshop({ w: 12, d: 9, mat: false, props: false })` | Prevents mat z-fighting and workshop props (pliers, monitors) from poking through the 500-table grid. |
| Mass instancing | `assetParts(name)` + `assetBatch()` (`glb.js`, `extras.js`) | Instanced Forma GLB meshes (`arm_base`, `arm_joint`, `arm_hand`, `plate`, `bowl`) for all 500 tables; populate static batches once. |
| Continuous takes | Prefer one continuous `aN()` over mid-sentence cuts | Avoids jarring teleports when the same hero prop (e.g. model tower in Beats 4 & 5) evolves through an argument. |

## 3. Iteration & Audit Loop

Run this loop after every visual edit:

1. **Map timestamp to `(beat, act, u)`**: Read `video/site/data/timeline.json` (`start`, `duration`, `sentences`) and the scene share array in `scenes_a/b/c.js`. Align reveals to spoken sentence boundaries.
2. **Static typography & hygiene gate**:
   ```sh
   python3 video/tools/audit_text.py
   ```
   Must report `ISSUES: 0` (flags emojis, `·`, Unicode minus in stencil/mono, and verbose subtitles).
3. **Headless Chrome screenshot verification** (always inspect rendered pixels):
   - Serve `video/site/` locally on an ephemeral port and capture `shot.html?b=<beat>&a=<act>&u=<u>` at `960x540` (16:9) and, for wide scenes, `shot.html?b=<beat>&a=<act>&u=<u>&w=720&h=600` (4:3 projector check).
   - Check every screenshot for:
     - Edge cropping on left/right borders (especially on narrow viewports)
     - Overlapping text or colliding badges (`calloutCard` auto-measures widths, but verify world-space separation between adjacent cards)
     - Props clipping each other or the cutting mat
     - Z-fighting on horizontal surfaces (`y = 0.006` mat)
     - Contrast and readability at classroom-projector distance
     - Architectural accuracy (e.g., Polaroid routes to `VISION`, text routes to `EMBEDDINGS`, weights match `HANDOFF.md` facts)
4. **Live auto-sync verification**:
   ```sh
   mutagen sync list
   ```
   Confirm session `vla-site` is connected on both ends and `Status: Watching for changes`. Preview live hot-reload at `https://brain.ohrats.party/?dev=1`. Do **not** clobber collaborator edits with manual `scp` while Mutagen is active.
5. **Commit cleanly**: `video/.gitignore` excludes heavy media (`voice/`, `out/`, `frames/`, `vendor/`, Blender `kit/`). Commit only tracked source/docs changes.
