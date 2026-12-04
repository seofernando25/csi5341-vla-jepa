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
| Zero pop-in / pop-out | Toggle `.visible` ONLY when behind raised `studio_wall` scrim (`z < -0.84`) or strictly outside the 16:9 frustum; enforced by `audit_scene.py` `[POP-IN]`/`[POP-OUT]` | Eliminates background tables or props snapping into view (e.g., Beat 3 `warehouse` uses `cellX = 2.50, cellZ = 1.82` so zero non-hero tables appear in the close-up frustum). |
| Zero 3D intersections | Every distinct prop tagged with `_atomic`; enforced across all 10 beats by `audit_scene.py` `[FLOOR-CLIP]` and `[PROP-CLIP]` | Prevents discarded blocks (World Model), connectors, pedestals, or tilted floors from clipping into neighboring props. |
| Continuous IK kinematics | `stage.js` `task()` uses analytical 2-link IK (`armPose`), starts/ends at `park`, and loops via integer round-trips (`mode = 'loop'`) | Eliminates arm and bowl snaps at beat boundaries (`0:53`) and loop wraps. |
| Distance-adaptive depth | `gl.js` scales `near = clamp(camDist * 0.025, 0.03, 0.6)` and passes `near`/`far` into `post.finish()`; cutting mat tops sit at `y = 0.056` | Eliminates z-fighting across the 500-table warehouse crane-out. |
| 60+ FPS performance | `cv._dynamic = true` (`texSubImage2D`, no mipmaps), per-screen dirty keys, `studio_wall` horizontal bay culling, 128-step kinematic LUT in `field()`, cached post-FX uniform locations, analytic cofactor normals, DPR cap `1.75` | Keeps all 10 beats at `83 - 880 FPS` (`1.1 - 12.1 ms/frame`) on `1440x900` Retina. |

## 3. Spatial Zone Map (`video/site/js/world.js`)

| Beat | Global `g` | World Zone | Visual Staging |
|---|---|---|---|
| **1. Cold open** | `0..1` | Zone A (`x = 0`) | Hero arm places bowl and parks; `VLA-JEPA 2.77B` / `95%` callouts; cohesive stack slam into `< 2 GB EDGE DEVICE` box with double flap bonk. |
| **2. The bill** | `1..2` | Zone B (`x = -1.35`) -> Zone A | Sleek countertop `posTerminal()` prints upward-arcing receipt (`5.6 GB`, `73 ms`, `< 2 GB`); camera glides right to hero tower + `NO RETRAINING`. |
| **3. Task & stakes** | `2..3` | Zone A -> 500-table warehouse -> Zone A | Real-photo Polaroid (`real-rollout.jpg`) + instruction ticket + 7 move cards + `STEP / 280` counter; `studio_wall` drops into floor to reveal 500 full-scale workstations (`25 MISSES`); dives back to hero tower. |
| **4. Anatomy** | `3..4` | Zone A (`x = 0`) | Same hero tower expands into 5 labeled parts; `WORLD MODEL` slides back-left (`-0.20, -0.34`, clear of plate); cutaway `< 2 GB` rim comparison (`STILL OVER`). |
| **5. The cliff** | `4..5` | Zone A + Zone C (`x = 1.04`) | Same upright 4-floor hero tower compresses on left while live 3B1B coordinate plot draws `95 -> 81 -> 81 -> 80 -> 20/100` on right. |
| **6. Visual collapse** | `5..6` | Zone D (`x = 3.10`) | Cool-lit top-down split-channel board (`TEXT 1.00` intact vs real-photo `CAMERA 0.18` 2-bit pixelation), then swoop down to blind arm closing on air. |
| **7. Other cost** | `6..7` | Zone E (`x = 5.40..7.60`) | Top-down GPU profiler (`EAGER UNPACK 2x SLOWER` -> `CUDA GRAPH 1/4 TIME`), then swoop right as `1.5 GB` tower drops inside `< 2 GB` box. |
| **8. The search** | `7..8` | Zone F (`x = 9.80..11.85`) | Fourth-wall obsidian dark-mode 3-screen coding-agent command array (diffs, DAG, 8 workers, 500-seed matrix) -> gold bus to physical `~1 GB (-80%)` stack. |
| **9. The cheat** | `8..9` | Zone G (`x = 13.60..16.30`) | Hanoi VRAM heist into `CPU RAM` -> `PROPOSAL.MD` sweep highlight -> dual scales (`BEFORE 0.00 GB` vs `AT PEAK CAUGHT`). |
| **10. Close** | `9..10` | Zone H (`x = 18.20`) | Packed box seals and tapes (`1.5 GB / ~1 GB`, `FITS < 2 GB`) while hero arm completes bowl and parks. |
