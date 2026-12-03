# Video Codebase Handoff (`video/`)

Quick-start guide for auditing, editing, and iterating on **"Packing a Robot Brain"** (`https://brain.ohrats.party/`, CSI 5341 final presentation).

## 1. Architecture & Where to Edit

| Area | Files | What lives here |
|---|---|---|
| **Renderer & post-FX** | `site/js/gl.js`, `post.js`, `node.js`, `math.js`, `geom.js` | Custom WebGL2 PBR-lite engine, 2048 shadow map, MSAA/bloom/SSAO/DOF/ACES/vignette, **post-FX overlay pass** (`node.overlay = true`), responsive horizontal-FOV scaling (no black bars on 4:3/narrow screens), zero-scale `NaN` guard. |
| **Assets & workshop** | `site/js/glb.js`, `workshop.js` | Forma GLB loader (`asset`, `assetParts`), dark-slate spotlight workshop (`#252d30` pegboard, `mat` and `props` toggles, cutting mat top at `y = 0.006`). |
| **Props & typography** | `site/js/props.js`, `extras.js`, `stage.js` | `tower`, `shippingBox`, `arm`, `bowl`, `plate`, `receipt`, borderless Apple-keynote `calloutCard` (`Space Grotesk` + `IBM Plex Mono`), high-res `512x192` `kitchenScale`, instanced 500-table `field`, Hermite camera `path()`. |
| **Scenes (Beats 1–10)** | `site/js/scenes_a.js` (1–3), `scenes_b.js` (4–6), `scenes_c.js` (7–10) | Each beat maps to `[[share, builderFn], ...]`. Beats 4 and 5 are continuous single-take scenes (`[[1, a4]]`, `[[1, a5]]`). |
| **Player & UI** | `site/index.html`, `style.css`, `site/js/player.js`, `main.js` | Audio-driven 12 fps prop / display-rate camera player, Google Fonts loader (`document.fonts.ready`), floating borderless opening title (`0:00–4.8s`), monochrome SVG controls, captions, `/__sync` presenter relay, `vla-dev` hot-reload restore. |
| **Timing & docs** | `site/data/timeline.json`, `DESIGN.md`, `VISUAL_SCRIPT.md`, `GOAL.md` | Sentence-level narration timestamps (`t`, `e`), visual system rules, and beat-by-beat director's sheet. |
| **Tooling** | `tools/audit_text.py`, `tools/dev.mjs`, `tools/serve.mjs`, `tools/sync.mjs`, `tools/build_assets.mjs`, `site/shot.html` | Static typography/hygiene auditor, local dev server, prod server + `/__sync` + `/__dev`, Forma `.fp -> .glb` builder, local-only headless screenshot harness (`shot.html`, ignored by Mutagen). |

## 2. Standard Audit & Iteration Workflow

Read `.agents/skills/video-director/SKILL.md` for the full checklist. The fast loop:

1. **Check live sync first**:
   ```sh
   mutagen sync list
   ```
   Confirm `vla-site` (`video/site` <-> `coolify:/data/vla-brain/site`) is `Connected: Yes` and `Watching for changes`. Open `https://brain.ohrats.party/?dev=1` for automatic live hot reload. See `docs/VIDEO_HOSTING.md` for server/collaborator setup.
2. **Locate any timestamp**: Check `site/data/timeline.json` to map `mm:ss` to `(beat, act, u)`.
3. **Edit & run static audit**:
   ```sh
   python3 video/tools/audit_text.py
   ```
   Must pass with `ISSUES: 0` (catches emojis, middle dots `·`, Unicode minus in stencil/mono, and verbose >3-word callout subtitles).
4. **Visually verify via headless Chrome**: Render `shot.html?b=<beat>&a=<act>&u=<u>` (and `&w=720&h=600` for narrow/4:3 projector framing) and inspect the PNG before signing off.
5. **Commit tracked changes**: `video/.gitignore` excludes heavy media (`voice/`, `out/`, `frames/`, `vendor/`, Blender `kit/`). Never commit private keys, credentials, or `shot.html` to the server.

## 3. Current State (2026-12-03)

- **Done & verified**:
  - Borderless Apple-keynote floating typography (`Space Grotesk` + `IBM Plex Mono` + `Barlow Condensed`) over darker spotlight-lit workshop; zero emojis, zero middle dots (`·`), keyword-only callouts.
  - Dedicated WebGL2 post-FX overlay pass (`node.overlay = true`), zero-scale `NaN` black-box guard, responsive 16:9->4:3 FOV scaling (no black bars), and `y = 0.006` cutting-mat clearance across all scenes.
  - Beat 1: borderless opening title over live 3D frame (no opaque splash cover).
  - Beat 3: Polaroid routed to `VISION`, instruction strip to `EMBEDDINGS`; 500-table field upgraded to full instanced Forma GLB arms/plates/bowls with zero z-fighting.
  - Beat 4: unified one-take anatomy + World Model slide-out + `4 GB` rim comparison.
  - Beat 5: unified one-take 3Blue1Brown precision cliff (`16 -> 8 -> 4 -> 3 -> 2` bits, `81 / 81 / 80 / 20`).
  - Beats 6–10: steel dispatch gantry + visible job tray (`a7a`), raised CUDA graph bar (`a7b`), Tower-of-Hanoi floor-by-floor heist with instant per-floor `GPU VRAM` drops and round-trip copy-back (`a9a`), unobstructed dual scales (`a9b`), and clean closing summary (`a10`).
- **Next audit opportunities**:
  - Full end-to-end watch-through on a real projector (16:9 and 4:3) checking audio/caption pacing at every beat boundary (`u = 0` / `u = 1`).
  - Test presenter/follower sync (`/?present` and `/?follow`) across two browsers.

## 4. Exact Facts (Do Not Alter)

2.77B params; 475/500 = 95%; 5.6 GB; 73 ms per 7-action chunk; 280 step cap; 25 misses; backbone swap 31 vs 82 /100; decoder bits 8/4/3/2 -> 81/81/80/20; picture similarity 0.18; packed 1.5 GB at a quarter of the time; search ~1 GB (79–83% removed); 3 proposals gamed the metric.
