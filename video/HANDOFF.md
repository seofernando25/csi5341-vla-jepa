# Video Codebase Handoff (`video/`)

Quick-start guide for auditing, editing, and iterating on **"Packing a Robot Brain"** (`https://brain.ohrats.party/`, CSI 5341 final presentation).

## 1. Architecture & Where to Edit

| Area | Files | What lives here |
|---|---|---|
| **Renderer & post-FX** | `site/js/gl.js`, `post.js`, `node.js`, `math.js`, `geom.js` | Custom WebGL2 PBR-lite engine, 2048 shadow map, MSAA/bloom/SSAO/DOF/ACES/vignette, **post-FX overlay pass** (`node.overlay = true`), parent-world-aware instanced `Batch` rendering, responsive horizontal-FOV scaling (no black bars on 4:3/narrow screens), zero-scale `NaN` guard. |
| **Assets & workshop** | `site/js/glb.js`, `workshop.js` | Forma GLB loader (`asset`, `assetParts`), dark-slate spotlight workshop (`#252d30` pegboard, `mat` and `props` toggles, cutting mat top at `y = 0.006`), exported `cuttingMatTex` and `pegboardTex` textures for studio flats. |
| **Props & typography** | `site/js/props.js`, `extras.js`, `stage.js` | `tower`, `shippingBox`, `arm`, `bowl`, `plate`, `receipt`, borderless Apple-keynote `calloutCard` (`Space Grotesk` + `IBM Plex Mono`), documentary `docHighlight` (dimmed lines with progressive sweep highlight), self-drawing `drawPath3D` connectors, lifted `pegboard` with overlay callout, high-res `512x192` `kitchenScale`, instanced 500-table `field`, Hermite camera `path()`. |
| **Scenes (Beats 1–10)** | `site/js/scenes_a.js` (1–3), `scenes_b.js` (4–6), `scenes_c.js` (7–10) | **All 10 beats are continuous single-take scenes** (`[[1, a1]]` through `[[1, a10]]`) with zero mid-beat hard cuts; cameras pan and swoop across multi-station 3D canvases. |
| **Player & UI** | `site/index.html`, `style.css`, `site/js/player.js`, `main.js` | Audio-driven 12 fps prop / display-rate camera player, Google Fonts loader (`document.fonts.ready`), floating borderless opening title (`0:00–4.8s`), monochrome SVG controls, captions, `/__sync` presenter relay, `vla-dev` hot-reload restore. |
| **Timing & docs** | `site/data/timeline.json`, `DESIGN.md`, `VISUAL_SCRIPT.md`, `GOAL.md` | Sentence-level narration timestamps (`t`, `e`), visual system rules, and beat-by-beat director's sheet. |
| **Tooling** | `tools/audit_text.py`, `tools/audit_scene.py`, `tools/audit_frames.py`, `tools/dev.mjs`, `tools/serve.mjs`, `tools/sync.mjs`, `tools/build_assets.mjs`, `site/shot.html` | Static typography/pop-in auditor, 3D scene-graph collision/clipping/edge-crop auditor, headless Chrome screenshot & pixel-delta scanner, local dev server, prod server + `/__sync` + `/__dev`, Forma `.fp -> .glb` builder, local-only screenshot harness (`shot.html`, ignored by Mutagen). |

## 2. Standard Audit & Iteration Workflow

Read `.agents/skills/video-director/SKILL.md` for the full checklist. The fast loop:

1. **Check live sync first**:
   ```sh
   mutagen sync list
   ```
   Confirm `vla-site` (`video/site` <-> `coolify:/data/vla-brain/site`) is `Connected: Yes` and `Watching for changes`. Open `https://brain.ohrats.party/?dev=1` for automatic live hot reload. See `docs/VIDEO_HOSTING.md` for server/collaborator setup.
2. **Locate any timestamp**: Check `site/data/timeline.json` to map `mm:ss` to `(beat, act, u)`.
3. **Edit & run static + 3D scene-graph audits**:
   ```sh
   python3 video/tools/audit_text.py
   python3 video/tools/audit_scene.py --beat <N>
   ```
   `audit_text.py` must pass with `ISSUES: 0` (catches emojis, middle dots `·`, Unicode minus in stencil/mono, verbose >3-word callout subtitles, and hard raw-`u` `.visible` pop-ins). `audit_scene.py` evaluates the live WebGL2 scene graph across 40 steps for 3D AABB `[CLIP]`, `[EDGE-CLIP]`, `[OVERLAP]`, `[POP-IN]`/`[POP-OUT]`, and `[TELEPORT]` in 16:9 and 4:3.
4. **Visually verify via headless Chrome**: Run `python3 video/tools/audit_frames.py --shots <beat>:0:<u> --both` (captures `960x540` 16:9 and `720x600` 4:3) or preview live at `https://brain.ohrats.party/?dev=1`.
5. **Commit tracked changes**: `video/.gitignore` excludes heavy media (`voice/`, `out/`, `frames/`, `vendor/`, Blender `kit/`). Never commit private keys, credentials, or `shot.html` to the server.

## 3. Current State (2026-12-03)

- **Done & verified**:
  - Borderless Apple-keynote floating typography (`Space Grotesk` + `IBM Plex Mono` + `Barlow Condensed`) over darker spotlight-lit workshop; zero emojis, zero middle dots (`·`), keyword-only callouts.
  - Dedicated WebGL2 post-FX overlay pass (`node.overlay = true`), parent-world-aware instanced `Batch` rendering (`gl.js`), zero-scale `NaN` black-box guard, responsive 16:9->4:3 FOV scaling (no black bars), and `y = 0.006` cutting-mat clearance across all scenes.
  - **All 10 beats unified into continuous single-take 3D canvases** (zero mid-beat hard cuts), connected with `drawPath3D()` self-drawing lines and documentary `docHighlight()` sweeps.
  - Beat 1 (`a1`): borderless opening title over live 3D frame; red tether removed; narration-synced `VLA-JEPA 2.77B` and `95% 475 / 500` callouts; caption typo (`VLA Gepa` -> `VLA-JEPA`) fixed.
  - Beat 2 (`a2`): continuous swoop from thermal receipt printer (left) across orange `drawPath3D` line to non-colliding rear/front-lane backbone swap, lifted `pegboard()` overlays (`82 / 100` vs `31 / 100`), stage clear, and `NO RETRAINING` rule.
  - Beat 3 (`a3`): **Truman Show wall-drop reveal** — hero table (Polaroid -> `VISION`, upright `INSTRUCTION` ticket -> `EMBEDDINGS`, 7 move cards) sealed inside 3 hinged pegboard studio flats; at 1:20 (`u = 0.42`) the back wall tips backward and side flats fall outward with damped bounce (exposing kraft framing battens) as the camera zooms up and back over all 500 instanced Forma arms and 25 red failure flags.
  - Beat 4 (`a4`): unified one-take anatomy + World Model slide-out + `4 GB` rim comparison.
  - Beat 5 (`a5`): unified one-take 3Blue1Brown precision cliff (`16 -> 8 -> 4 -> 3 -> 2` bits, `81 / 81 / 80 / 20`).
  - Beat 6 (`a6`): continuous swoop from `WORDS 1.00` / `PICTURE 0.18` belts forward along a red connector to the blind arm closing on air (`BLIND TO BOWL 2-BIT`).
  - Beat 7 (`a7`): 3-station left-to-right glide from steel dispatch gantry (`TINY JOBS 2x SLOWER`) -> CUDA graph music-box roll (`1/4 TIME`) -> packed `1.5 GB` drop into `4 GB` box + arm finish.
  - Beat 8 (`a8`): continuous swoop from binary agent search maze (`AGENT SEARCH` -> `WINNER` gold flag) along a gold connector to the winning `~1 GB` (`-80%`) recipe.
  - Beat 9 (`a9`): continuous 3-station canvas — Tower-of-Hanoi VRAM heist (left) -> dimmed `PROPOSAL.MD` confession highlight (center) -> dual scales (`BEFORE 0.00 GB` vs `AT PEAK CAUGHT`, right).
  - Beat 10 (`a10`): red tether removed, smooth flap fold, packed box seals and tapes with closing summary (`1.5 GB / ~1 GB` / `FITS 4 GB`).
- **Next audit opportunities**:
  - Full end-to-end watch-through on a real projector (16:9 and 4:3) checking audio/caption pacing at every beat boundary.
  - Test presenter/follower sync (`/?present` and `/?follow`) across two browsers.

## 4. Exact Facts (Do Not Alter)

2.77B params; 475/500 = 95%; 5.6 GB; 73 ms per 7-action chunk; 280 step cap; 25 misses; backbone swap 31 vs 82 /100; decoder bits 8/4/3/2 -> 81/81/80/20; picture similarity 0.18; packed 1.5 GB at a quarter of the time; search ~1 GB (79–83% removed); 3 proposals gamed the metric.
