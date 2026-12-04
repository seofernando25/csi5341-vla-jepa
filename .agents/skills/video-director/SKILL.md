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

## 2. Token-Efficient Navigation & Unified World Rules (`DESIGN.md`, `world.js`)

- **Start from `video/DESIGN.md`, never read all of `world.js`**: `video/DESIGN.md` holds the exact X/Z footprints, pad clearances, `Y0 = 0.056`, Q&A Easter egg coordinates, shader modes (`0..4`), and `geom.js` primitives. Grep for the target zone anchor (`prX`, `x6`, `x7L`, `x8M`, `x9O`, `x10`, `qaEggs`) and read only that slice.
- **One persistent 3D world**: All 10 beats live as spatial zones on a single continuous studio floor in `video/site/js/world.js`, driven by `g` (`0..10`) and one continuous Hermite camera `path()`, followed by the looping Q&A tour (`qaCam`, `qaTick`, `q` in `0..1`).
- **Zero-pop-in occlusion invariant**: Never toggle `.visible` on any prop, group, or `Batch` inside the unoccluded 16:9 frustum. Place Q&A-only props near Beat 10 strictly outside the `g=10 -> q=0` handover frustum (`x > x10 + 0.56` at `z ~ 0.28`) so they glide into view naturally.
- **Zero z-fighting & zero UV smear**:
  - Adjacent pads/desks must leave `>= 4 cm` horizontal clearance; sub-decks sit `>= 6 mm` below `Y0`.
  - Textured flat surfaces (`stationPad` baize felt, monitor screens) MUST use flat `planeGeom()` — never wrap a 2D texture onto a thin 6-face `box` (smears edges and fails `[UV-SMEAR]`).
- **Depth-write & `focusPoint` DOF rule**: Never use `mode = 2` (`depthMask(false)`) on readable foreground 3D props (receipts, screens) or DOF will sample the wall behind them and blur the text. Use `mode = 1` and pass `{ focusPoint: [x,y,z] }` on camera keyframes (`stage.js` `path()`).
- **Continuous IK & physical contact (`stage.js`, `props.js`)**: `armPose` starts/ends at `park`; `moveBowl` uses continuous jaw squeeze/release (`gripAmt` `0..1`, `0.072 -> 0.056 m` flush against the `0.053 m` bowl rim), carry inertia tilt, and contact-shadow fade on lift.
- **High-craft procedural geometry**: Prefer smooth multi-segment `latheGeom` / `wedgeGeom` / `capsuleShellGeom` (`props.js`, `geom.js`) and `mode = 4` dielectric glass over flat cylinders or low-poly placeholders.

## 3. Performance & Rendering Invariants (`gl.js`, `post.js`, `extras.js`, `world.js`)

- **Shader modes**: `0` solid PBR, `1` textured opaque PBR (`rough >= 0.95` enables plush velvet/baize grazing sheen), `2` alpha-blended decal/overlay (`depthMask(false)`), `3` unlit, `4` 2-pass translucent dielectric glass/gelatin.
- **Distance-adaptive depth precision**: `gl.js` scales `near` dynamically with camera distance (`Math.max(0.03, Math.min(0.6, camDist * 0.025))`) and passes `near`/`far` to `post.finish()`.
- **Fast dynamic canvases**: Mark animated 2D canvases with `cv._dynamic = true` (`texSubImage2D`, no mipmaps) and give multi-screen beats independent dirty keys.
- **Sightline-aware culling**: Cull `studio_wall` bays and station zones against BOTH `cam.eye[0]` and `cam.target[0]` (`minX .. maxX`) so oblique corridor glides never clip the wall into void.
- **Precomputed mass kinematics**: `field()` in `extras.js` uses a 128-step precomputed kinematic LUT for the 500 robots.
- **Typography hygiene**: Borderless luminous off-white `calloutCard` overlays (`node.overlay = true`), `<= 3` words per subtitle, zero emojis, zero middle dots (`·`), zero Unicode minus (`−`) in mono/stencil text.

## 4. Mandatory Audit & Verification Loop

Run after every edit to `video/site/` or `video/script.md`:

1. **Static typography & syntax gate**:
   ```sh
   node --check video/site/js/world.js
   python3 video/tools/audit_text.py
   ```
   Must report `ISSUES: 0`.
2. **Unified 3D scene-graph gate** (checks all 10 beats + 40 Q&A steps):
   ```sh
   python3 video/tools/audit_scene.py --steps 20
   ```
   Must report **`0 finding(s)`** across all checks: `[FLOOR-CLIP]`, `[PROP-CLIP]`, `[POP-IN]`/`[POP-OUT]`, `[FLOOR-PEN]`, `[UV-SMEAR]`, `[Z-FIGHT]`, `[EDGE-CLIP]`, and `[OVERLAP]`.
3. **One-command visual verification**: Capture headless-Chrome frames with `video/tools/snap.py` (never write ad-hoc HTTP servers):
   ```sh
   python3 video/tools/snap.py --g 1.46 --out /tmp/b2.png
   python3 video/tools/snap.py --qa 0.86 --out /tmp/qa.png
   python3 video/tools/snap.py --qa 0.86 --eye -1.11,0.10,0.37 --target -1.17,0.06,0.28 --fov 26 --out /tmp/macro.png
   ```
4. **Live Mutagen check**: Run `mutagen sync list` to confirm the live site sync session is connected on both ends (`Status: Watching for changes`).
