# Visual Design & Codebase Organization (`video/`)

Visual direction, rendering invariants, and spatial zone map for **"Packing a Robot Brain"** (CSI 5341 final presentation film, `https://brain.ohrats.party/`).

## 1. Visual Language: Unified Zero-Cut 3D Documentary Studio

- **Zero-cut unified world (`world.js`, `player.js`)**: All 10 beats inhabit one persistent WebGL2 studio floor (`g` in `[0, 10]`) traversed by a single continuous Hermite camera `path()` with zero scene swaps, zero `#dip` flashes, and zero beat-boundary snaps (`autoAdvance = true`).
- **Architectural Forma environment**: A continuous 13-bay beveled 3D wall (`site/forma/studio_wall.fp` -> `studio_wall.glb`, dark acoustic felt, slate dado, brushed steel rails/pilasters, walnut vertical slats, floating shelf) frames the corridor and lowers smoothly into the floor during Beat 3's 500-table crane-out.
- **Documentary clarity (Bobby Broccoli / 3Blue1Brown / Fern style)**:
  - Analytical beats use crisp top-down or architectural boards rendered on live `2D <canvas>` textures (`Beat 5` coordinate cliff plot, `Beat 6` split-channel `TEXT 1.00` vs real-photo `CAMERA 0.18` quantization, `Beat 7` horizontal GPU profiler timeline).
  - Beat 8 breaks the fourth wall into an obsidian dark-mode 3-screen coding-agent command array (live `recipe_patch.py` diff stream, branching search DAG, 8 parallel workers, and 500-position evaluation matrix) before bridging back to the physical `~1 GB` stack.
- **Information layer & captions**:
  - Borderless luminous `calloutCard` overlays (`node.overlay = true`, `Space Grotesk` + `IBM Plex Mono`, `<= 3` words/subtitle, zero opaque boxes).
  - Compact single-line floating captions (`<= 6` words per chunk) with active-word gold highlighting (`#ffd166`) driven by Whisper word timings.

## 2. Engineering, Spatial & Performance Invariants

| Invariant | Rule / Implementation | Failure Prevented |
|---|---|---|
| Zero pop-in / pop-out | Toggle `.visible` ONLY behind raised `studio_wall` (`z < -0.84`) or strictly outside the 16:9 frustum; Q&A-only props near Beat 10 must sit outside the `g=10 -> q=0` handover frustum (`x > x10 + 0.56` at `z ~ 0.28`). Enforced by `audit_scene.py` `[POP-IN]`/`[POP-OUT]`. | Eliminates background tables or Easter eggs snapping into view. |
| Zero 3D intersections & z-fighting | Every distinct prop tagged with `_atomic`; adjacent pads/desks must leave `>= 4 cm` horizontal clearance; sub-decks stay `>= 6 mm` below `Y0 = 0.056`. Enforced across all 10 beats + 40 Q&A steps by `audit_scene.py` `[FLOOR-CLIP]`, `[PROP-CLIP]`, and `[Z-FIGHT]`. | Prevents desk/mat coplanar z-fighting (e.g., Beat 8 obsidian desk vs Beat 7R/8R mats) and prop clipping. |
| Zero UV smear on thin slabs | Textured flat surfaces (`stationPad` baize felt, monitor screens) use flat `planeGeom()` facing `+Y`/`+Z`; never wrap a 2D texture onto a thin 6-face `box` (enforced by `[UV-SMEAR]`). | Eliminates stretched lines on mat/rail bevels. |
| Depth-writing & `focusPoint` DOF | Readable 3D props (receipts, screens) MUST use `mode = 1` (opaque depth-writing), NEVER `mode = 2` (`depthMask(false)` causes DOF to sample the wall behind them). Set `{ focusPoint: [x,y,z] }` on camera keyframes (`stage.js` `path()`); `post.js` keeps `±max(0.08, focus*0.14)` tack-sharp. | Eliminates blurred receipts and focus-plane drift. |
| Sightline-aware culling | Cull `wallBays` and zones against BOTH `cam.eye[0]` and `cam.target[0]` (`minX - 7.5 .. maxX + 9.5`) in `qaTick`. | Eliminates abrupt studio-wall cutoffs into void on return glides. |
| Continuous IK & physical grip | `stage.js` `task()` uses analytical 2-link IK (`armPose`), continuous jaw squeeze/release (`gripAmt` `0..1`, `0.072 -> 0.056 m` flush against the `0.053 m` bowl rim), carry inertia tilt, and contact-shadow fade on lift. | Eliminates arm snaps and floating-bowl air gaps. |
| 60+ FPS performance | `cv._dynamic = true` (`texSubImage2D`), per-screen dirty keys, `studio_wall` bay culling, 128-step LUT in `field()`, cached post-FX uniforms, DPR cap `1.75`. | Keeps all 10 beats at `83 - 880 FPS` on Retina. |

## 3. Spatial Footprint & World Map (`video/site/js/world.js`)

**Read this map before opening `world.js`** — jump directly to the relevant zone instead of scanning the full file.
- **Global constants**: bench felt surface `Y0 = 0.056`; `studio_wall` plane `z = -0.84` (13 bays, `i = -2..10`, step `2.40 m`); `stationPad(x, z, w, d)` adds `+0.030 m` satin-walnut cushion rails on all 4 sides (`rh = Y0 + 0.004`, brass corner inlays).
- **Spatial placement rules**:
  - *On a bench*: rest prop bottom at exact `y = Y0` (`0.056`) and keep `>= 0.06 m` inside the pad's `w/2`, `d/2` inner felt bounds (clear of walnut rails).
  - *In front / beside / behind*: camera looks from `+Z` toward `-Z`; `+Z` = toward camera ("in front"), `-Z` = toward studio wall ("behind", max `z = -0.78` clear of wall), `-X` = left, `+X` = right.

| Zone | Beats (`g`) | Center `(x, z)` | Outer X Span (incl. rails) | Outer Z Span | Key Props & Anchors |
|---|---|---|---|---|---|
| **Zone B** | Beat 2 (`1..2`), Q&A `q~0.86` | `prX = -1.35, prZ = 0.06` | `-1.83 .. -0.87` | `-0.395 .. +0.515` | Square-style `posTerminal` (`pr2`), upward `strips2` receipt (`mode=1`), Matrix Red/Blue capsules (`pills` at `[prX+0.18, Y0, prZ+0.22]`). |
| **Zone A** | Beats 1, 3, 4, 5-L | `x = 0.02, z = 0.08` | `-0.76 .. +0.80` | `-0.45 .. +0.61` | Hero `task()` (`arm`, `bowl`, `plate`), `tw_hero`, `bx1`/`bx4`, Beat 3 Polaroid/ticket/cards/counter, 500-table `warehouse`. |
| **Zone C** | Beat 5-R (`4..5`) | `x = 1.04, z = -0.14` | — (monitor stand) | — | Live 3B1B precision-cliff plot (`board5`, `drawPlot5`). |
| **Zone D** | Beat 6 (`5..6`), Q&A `q~0.66` | `x6 = 3.10, z = 0.00` | `+2.17 .. +4.03` | `-0.655 .. +0.655` | Flat split-channel `TEXT`/`CAMERA` board, blind arm `T6`, Origami Unicorn (`uni` at `[x6+0.34, Y0, 0.42]`). |
| **Zone E-L** | Beat 7-L (`6..7`), Q&A `q~0.54` | `x7L = 5.40, z = 0.00` | `+4.445 .. +6.355` | `-0.705 .. +0.705` | Flat GPU timeline `prof7` (`1.42 x 0.72`), 2001 TMA-1 Monolith pit (`monolith` at `[x7L-0.52, Y0, -0.50]`). |
| **Zone E-R** | Beat 7-R (`6..7`) | `x7R = 7.60, z = 0.00` | `+6.57 .. +8.63` | `-0.73 .. +0.73` | Packed `1.5 GB` arm/box/tower (`T7`, `bx7`, `tw7`). |
| **Zone F-L** | Beat 8-L (`7..8`), Q&A `q~0.34..0.48` | `x8M = 9.80, z = -0.25` | `+8.73 .. +10.87` | `-0.94 .. +0.44` | Grounded obsidian desk (`2.14 x Y0 x 1.38`, `10 cm` clear of 7-R, `4.5 cm` clear of 8-R), 3-screen array (`scr8C/L/R`), Matrix rain (`drawMatrixRain`). |
| **Zone F-R** | Beat 8-R (`7..8`) | `x8R - 0.08 = 11.77, z = -0.10` | `+10.915 .. +12.625` | `-0.83 .. +0.63` | Final `~1 GB` cutaway box & thinned tower (`tw8`). |
| **Zone G** | Beat 9 (`8..9`), Q&A `q~0.18..0.29` | `x9O = 14.90, z = 0.00` | `+13.22 .. +16.58` | `-0.73 .. +0.73` | Hanoi VRAM heist (`ag9`, `cpu9`, `sc9`), `doc9` (`PROPOSAL.MD`), HAL 9000 eye (`hal` on wall rail `[x9O-0.14, Y0+0.34, -0.81]`). |
| **Zone H** | Beat 10 (`9..10`), Q&A `q~0.00..0.12` | `x10 = 18.20, z = 0.08` | `+17.27 .. +19.13` | `-0.525 .. +0.685` | Sealed `< 2 GB` box (`bx10X = x10+0.32`), hero arm `T10`, Portal Companion Cube (`compCube` at `[x10+0.62, Y0+0.038, 0.28]`, off-screen at `q=0`). |

## 4. Shader Modes & Procedural Primitives Quick Reference

- **`gl.js` material modes (`node.mode`, `node.mat = [rough, metal, emissive]`)**:
  - `0`: solid PBR (`uMat.x >= 0.95` skips coarse shader noise).
  - `1`: textured opaque PBR (`uMat.x >= 0.95` adds soft pool-table baize/velvet grazing sheen).
  - `2`: alpha-blended sprite/decal (`depthMask(false)` — use ONLY for contact shadows, caustics, and `overlay` cards).
  - `3`: unlit.
  - `4`: translucent dielectric gelatin/glass (2-pass back-then-front culling, Beer-Lambert edge depth, dual studio specular).
- **`geom.js` primitives**: `boxGeom`, `cylGeom`, `sheetGeom`, `planeGeom`, `latheGeom`, `wedgeGeom`, `capsuleShellGeom`, `capsuleSeamBandGeom`, `capsuleBeadsGeom`.
