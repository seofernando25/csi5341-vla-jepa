# Video Codebase Handoff (`video/`)

Quick-start guide for auditing, editing, and iterating on **"Packing a Robot Brain"** (`https://brain.ohrats.party/`, CSI 5341 final presentation).

## 1. Architecture & Where to Edit

| Area | Files | What lives here |
|---|---|---|
| **Unified 3D world** | `site/js/world.js` | Single persistent zero-cut studio world across all 10 beats (`g` in `[0, 10]`), continuous Hermite `cam(g)`, lighting mood transitions (warm workshop / cold Beat 6 / obsidian dark-mode Beat 8), and horizontal zone/wall culling. |
| **Renderer & post-FX** | `site/js/gl.js`, `post.js`, `node.js`, `math.js`, `geom.js` | Custom WebGL2 PBR-lite engine, 2048 shadow map, distance-adaptive `near`/`far` planes, `texSubImage2D` dynamic canvas fast path (`_dynamic`), analytic cofactor normals, cached post-FX uniform locations, post-FX overlay pass (`node.overlay = true`), responsive 16:9->4:3 FOV. |
| **Forma assets & props** | `site/forma/*.fp`, `site/assets/*.glb`, `site/assets/real-rollout.jpg`, `site/js/glb.js`, `props.js`, `extras.js`, `stage.js` | Forma 3D models (`studio_wall.glb`, `arm_base/joint/hand.glb`, `bowl.glb`, `plate.glb`, etc.), countertop `posTerminal()`, real-photo `polaroid()`, continuous IK `task()` (`park`-to-`park` + `'loop'`), 128-step LUT 500-table `field()`, borderless `calloutCard`, `docHighlight`, `drawPath3D`. |
| **Player, UI & captions** | `site/index.html`, `style.css`, `site/js/player.js`, `main.js` | Zero-cut `world.js` player (`autoAdvance = true`, no `#dip` flash), compact `<= 6`-word floating captions with active-word gold highlight (`#ffd166`), `/__sync` presenter relay, `vla-dev` hot-reload restore. |
| **Script & audio** | `video/script.md`, `tools/final_voice.py`, `tools/make_site_data.py`, `site/data/timeline.json`, `site/audio/*.m4a` | Student-presentation `v13` script (`346.7 s` at 149 wpm, `< 2 GB` edge-device framing), Gemini TTS per-beat generator, Whisper word-level alignment builder. |
| **Audits & dev tooling** | `tools/audit_text.py`, `tools/audit_scene.py`, `tools/snap.py`, `tools/build_slides.py`, `tools/audit_frames.py`, `tools/build_assets.mjs`, `site/shot.html`, `slides/presentation.pdf` | Static typography auditor, unified-world + Q&A 3D auditor (`[FLOOR-CLIP]`, `[PROP-CLIP]`, `[POP-IN]`/`[POP-OUT]`, `[UV-SMEAR]`, `[Z-FIGHT]`, `[EDGE-CLIP]`, `[OVERLAP]`), one-command screenshot CLI (`snap.py`), standalone 12-slide 16:9 professor reference PDF generator (`build_slides.py` -> `slides/presentation.pdf`), Forma builder. |

## 2. Standard Audit & Iteration Workflow

Read `.agents/skills/video-director/SKILL.md` for full rules. The fast loop:

1. **Verify Mutagen live sync**: `mutagen sync list` -> confirm `vla-site` (`video/site` <-> `coolify:/data/vla-brain/site`) is `Connected: Yes` and `Watching for changes`. Preview at `https://brain.ohrats.party/?dev=1`.
2. **Edit & run gates**:
   ```sh
   node --check video/site/js/world.js
   python3 video/tools/audit_text.py
   python3 video/tools/audit_scene.py --steps 20
   ```
   Both must pass with **`0` issues / `0` findings**.
3. **Re-record individual beats (if `script.md` changed)**:
   ```sh
   cd video && rm -f voice/final/wNN.json
   ../.venv/bin/python3 tools/final_voice.py <beat_numbers...> && ../.venv/bin/python3 tools/make_site_data.py
   ```
   Clean any Whisper spellings of `VLA-JEPA` or `CUDA` in `site/data/timeline.json`.
4. **Rebuild Forma assets (if `.fp` changed)**: `node video/tools/build_assets.mjs <name>`.

## 3. Current State (2026-12-04)

- **Done & verified**:
  - **Unified zero-cut `world.js` architecture**: all 10 beats run on one continuous studio floor with zero scene swaps, zero `#dip` flashes, and zero pop-ins (`audit_scene.py` checks `[FLOOR-CLIP]`, `[PROP-CLIP]`, `[POP-IN]`/`[POP-OUT]`, `[EDGE-CLIP]`, and `[OVERLAP]` -> `0 finding(s)` across 200 frames).
  - **Student-presentation `v13` script** (`346.7 s`): `< 2 GB` edge-device framing, smaller-backbone detour removed, AI-isms stripped across Beats 3, 4, 5, 8, and 9; compact word-highlighted captions live.
  - **Visual & asset upgrades**: Plush pool-table baize felt workbenches with satin walnut rails & brass corners (`workshop.js`, `gl.js` velvet sheen); Square-Terminal-style `posTerminal()` with depth-writing razor-sharp thermal receipt and `focusPoint` DOF (`props.js`, `gl.js`, `post.js`, `stage.js`); smooth `latheGeom` glazed ceramic bowl, porcelain-and-gilt plate, and Franka-style articulated parallel-jaw robot arm physically clamping the bowl; Q&A Easter eggs (two-piece translucent `mode=4` Matrix red/blue microbead capsules with caustics, mirrored Rezmason Matrix digital rain, Portal Weighted Companion Cube, 2001 TMA-1 Monolith in Tycho pit, HAL 9000, Origami Unicorn); sightline-aware Q&A return glide.
  - **Performance**: `83 - 880 FPS` (`1.1 - 12.1 ms/frame`) across all 10 beats on `1440x900` Retina via `studio_wall` bay culling, 128-step kinematic LUT in `field()`, `texSubImage2D` dynamic canvases, per-screen dirty keys, and cached post-FX uniforms.

## 4. Exact Facts (Do Not Alter)

2.77B params; 475/500 = 95%; 5.6 GB; 73 ms per 7-action chunk; 280 step cap; 25 misses; target `< 2 GB` edge device; World Model 0.49B unused at inference; decoder bits 16/8/4/3/2 -> 95/81/81/80/20; picture similarity 0.18; packed 1.5 GB at a quarter of the time (CUDA graph + 1-pass action head); agent search ~1 GB (~80% removed); 3 proposals gamed the pre-run memory metric.
