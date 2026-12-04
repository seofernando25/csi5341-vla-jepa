---
name: video-director
description: Direct, audit, and iterate on the unified zero-cut WebGL2 presentation film (video/site/). Use whenever editing world.js, Forma assets, narration script, captions, camera paths, or lighting, or when reviewing rendered frames for pop-ins, intersections, z-fighting, or framerate.
---

# Video Director & Visual Auditor

Review rendered pixels and automated 3D scene-graph checks, never code alone. Every edit to `video/site/` must pass static typography checks, unified-world 3D collision and pop-in audits, visual screenshot verification, and live Mutagen auto-sync.

## 1. Narrative & Script Standards (`video/script.md`)

- **Student presentation tone (`v13`)**: Plain, factual, conversational grad-school voice. Target framing is a **small edge device (`< 2 GB`)**, pushing toward `~1 GB`. Do not reintroduce the old `4 GB` framing or the smaller-backbone (`82 -> 31`) detour.
- **No AI-isms**: Avoid formulaic antithesis (`"It is not X, it is Y"`, `"Even X, so Y"`, `"Nothing was X, just Y"`), dramatic hype (`"every good recipe starts here"`), and em dashes.
- **Captions (`main.js`, `style.css`)**: Compact single-line floating pill (`<= 6` words per chunk) with active-word gold highlight (`#ffd166`) driven by Whisper word timings in `site/data/timeline.json`.

## 2. Unified Zero-Cut Architecture & Scene Organization (`world.js`, `player.js`)

- **One persistent 3D world**: All 10 beats live as spatial zones on a single continuous studio floor in `video/site/js/world.js`, driven by one global progress parameter `g` (`0..10`) and one continuous Hermite camera `path()`. `player.js` advances across beat audio boundaries with `autoAdvance = true` (zero `#dip` flash, zero camera snap).
- **Zero-pop-in occlusion invariant**: Never toggle `.visible = true` or `false` on any prop, group, or instanced `Batch` (such as Beat 3's 500-table `warehouse`) while any part of its bounding box is unoccluded inside the 16:9 camera frustum. Either:
  1. Place non-hero geometry strictly behind the raised `studio_wall` scrim (`z < -0.84`) or outside the horizontal frustum before toggling, OR
  2. Animate it physically (slide up from below the floor, scale smoothly over `>= 0.12` beat duration, or enter from off-screen).
- **Continuous kinematics (`stage.js`, `props.js`)**: All robot arm motion runs through the analytical 2-link IK solver (`armPose`). Every cycle starts and ends at the compact `park` posture; looping beats (Beat 3) use `task().set(..., 'loop')` over an exact integer number of round-trips so neither the arm nor the bowl ever snaps.
- **Real assets over placeholders**: Use Forma `.fp -> .glb` 3D geometry (`studio_wall.glb`, `arm_*.glb`, `bowl.glb`, `plate.glb`) instead of flat stretched textures, and use real experiment media (`assets/real-rollout.jpg`) in Beat 3's Polaroid and Beat 6's 2-bit visual collapse channel.

## 3. Performance & Rendering Invariants (`gl.js`, `post.js`, `extras.js`, `world.js`)

- **Distance-adaptive depth precision**: `gl.js` scales `near` dynamically with camera distance (`Math.max(0.03, Math.min(0.6, camDist * 0.025))`) and passes `near`/`far` to `post.finish()` to prevent z-fighting during wide crane-outs.
- **Fast dynamic canvases**: Mark animated 2D canvases with `cv._dynamic = true` so `gl.js` updates them in place via `texSubImage2D` without rebuilding mipmaps. Give multi-screen beats (Beat 8) independent per-screen dirty keys.
- **Zone & bay frustum culling**: Cull off-screen studio zones and `studio_wall` bays (`Math.abs(bayX - camX) < 4.5`) so active draw items stay around ~150/frame.
- **Precomputed mass kinematics**: `field()` in `extras.js` uses a 128-step precomputed kinematic LUT (`lutOk`/`lutFail`) for the 500 robots (zero per-frame IK or heap allocations).
- **Typography hygiene**: Borderless luminous off-white `calloutCard` overlays (`node.overlay = true`), `<= 3` words per subtitle, zero emojis, zero middle dots (`·`), zero Unicode minus (`−`) in mono/stencil text.

## 4. Mandatory Audit & Verification Loop

Run after every edit to `video/site/` or `video/script.md`:

1. **Static typography & syntax gate**:
   ```sh
   node --check video/site/js/world.js
   python3 video/tools/audit_text.py
   ```
   Must report `ISSUES: 0`.
2. **Unified 3D scene-graph gate** (checks all 10 beats, 200 frames):
   ```sh
   python3 video/tools/audit_scene.py --steps 20
   ```
   Must report **`0 finding(s)`** across all five checks: `[FLOOR-CLIP]` (intra-tower floors), `[PROP-CLIP]` (general 3D AABB intersections), `[POP-IN]`/`[POP-OUT]` (frustum + scrim-occlusion visibility toggles), `[EDGE-CLIP]` (16:9 and 4:3), and `[OVERLAP]` (2D overlay cards).
3. **Visual verification**: Capture headless Chrome screenshots via `shot.html?b=<beat>&a=0&u=<u>&w=960&h=540` (and verify live at `https://brain.ohrats.party/?dev=1`).
4. **Live Mutagen check**: Run `mutagen sync list` to confirm `vla-site` is connected on both ends (`Status: Watching for changes`).
