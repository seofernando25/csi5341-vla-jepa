# Visual Design & Codebase Organization (`video/`)

Visual direction, rendering invariants, and scene-by-scene structure for **"Packing a Robot Brain"** (CSI 5341 presentation film, `https://brain.ohrats.party/`).

## 1. Visual Language: Spotlight Diorama + Documentary 3D Canvas

- **Physical world**: Dark-slate spotlight workshop (`workshop.js`, `#252d30` pegboard, low ambient fill, warm key sun, strong vignette) with Forma GLB props (`arm_base`, `arm_joint`, `arm_hand`, `bowl`, `plate`, `spool`, `monitor`, `pliers`), PBR-lite lighting, 2048 shadow map, and HDR post-processing (bloom, SSAO, DOF, ACES, film grain).
- **Continuous 3D canvas (Bobby Broccoli style)**: Every beat (`a1`–`a10`) is a single continuous take with zero mid-beat hard cuts. Multi-part arguments are laid out as physical stations across a wide workbench connected by self-drawing `drawPath3D()` lines, documentary `docHighlight()` sheets (dimmed context with progressive sweep highlight on the spoken lines), and smooth Hermite camera swoops (`path()`).
- **Information layer (WebGL2 post-FX overlay pass)**: Explanatory typography, leader lines, rim lines, and graph curves render via `node.overlay = true` **after** `post.finish()` with `gl.clear(gl.DEPTH_BUFFER_BIT)` and shadowless lighting (`gl.js`).
  - **Borderless, keyword-only typography**: `calloutCard(title, sub, { accent, badge, w, h, cw })` renders luminous off-white (`#faf7f0`) `Space Grotesk` display type + soft dark drop-shadow halos + bright accent `IBM Plex Mono` numbers directly over the scene — **no opaque cards, no paper boxes, no colored side borders**.
  - **Minimal copy**: narration speaks over the visuals; keep callouts to keywords and numbers (`<= 3` words per subtitle, enforced by `tools/audit_text.py`).
  - **Banned characters**: zero emojis (use monochrome SVG), zero middle dots (`·`), zero Unicode minus (`−`) in stencil/mono text.
  - **Responsive framing**: when `aspect < 16/9`, `gl.js` widens vertical FOV to preserve 16:9 horizontal framing with **no black bars** and no cropped edges.

## 2. Engineering & Geometry Invariants

| Invariant | Value / Rule | Why |
|---|---|---|
| Cutting mat top | `y = 0.006` (`workshop.js`) | Anything resting on the mat must sit at `y >= 0.008` (props/floors) or `y >= 0.012` (boxes/towers) to avoid z-fighting. |
| Instanced `Batch` transforms | `gl.js` multiplies `node.world` onto `Batch` instances when non-identity | Allows parented instanced props (such as `pegboard()` pegs) to move and scale smoothly with their parent node without overhead on world-space batches (`field()`). |
| Large grids & multi-station beats | `workshop({ w: 10..12, d: 6..11, mat: false, props: false })` | Prevents cutting-mat z-fighting and workshop props from poking through wide stations or the 500-table grid; use per-station mat pads where needed. |
| Mass instancing | `assetParts(name)` + `assetBatch()` (`glb.js`, `extras.js`) | Renders all 500 miniature Forma arms, plates, and bowls in instanced WebGL2 draw calls; static parts populate once. |
| Continuous takes | All 10 beats use `[[1, aN]]` | Eliminates mid-beat jump cuts; cameras glide between stations and scale reveals happen in-world. |
| Zero splash cover | No `#start` overlay in `index.html` | Page opens directly on frame 0 (or restored `vla-dev` timestamp on hot reload). |
| Live auto-sync | Mutagen session `vla-site` (`video/site` <-> `coolify:/data/vla-brain/site`) | Required while editing; verify via `mutagen sync list` and preview at `https://brain.ohrats.party/?dev=1`. |

## 3. Codebase Map (`video/site/js/`)

| File | Responsibility |
|---|---|
| `gl.js`, `post.js`, `node.js`, `math.js`, `geom.js` | Custom WebGL2 renderer (shadow pass, HDR solid + sprite passes, post-FX chain, post-FX `overlay` pass, parent-world-aware `Batch` drawing), scene graph (`Node`, `Batch`), math and primitive geometry. |
| `glb.js` | Forma GLB loader (`loadAssets`, `asset`, `assetParts`). |
| `workshop.js` | Plywood bench, cutting mat (`mat` toggle, exported `cuttingMatTex`), pegboard wall (exported `pegboardTex`), shelves, background monitors/pliers (`props` toggle). |
| `props.js` | Reusable diorama props (`tower`, `setThin`, `shippingBox`, `arm`, `bowl`, `plate`, `receipt`, `moveCard`, `polaroid`), borderless `calloutCard`, documentary `docHighlight`, and self-drawing `drawPath3D`. |
| `extras.js` | Specialized props: lifted `pegboard` with overlay callout, `kitchenScale`, `agent`, `flag`, `belt`, `tile`, `dial`, `envelope`, and instanced 500-table `field`. |
| `stage.js` | Lighting moods (`warm`/`cold`), `LAYOUT`, `GB` height unit, `task()` bowl-on-plate animation, monotone Hermite camera `path()`. |
| `scenes_a.js` | Beats 1–3 (`a1`, continuous `a2`, Truman Show wall-drop `a3`). |
| `scenes_b.js` | Beats 4–6 (continuous `a4`, continuous 3B1B cliff `a5`, continuous belts-to-blind-arm `a6`). |
| `scenes_c.js` | Beats 7–10 (continuous 3-station `a7`, continuous maze-to-recipe `a8`, continuous heist-to-proposal-to-scales `a9`, `a10` close). |
| `player.js`, `main.js` | Audio-driven clock, UI controls, captions, volume persistence, presenter `/__sync`, hot-reload state restore. |

## 4. Beat-by-Beat Director's Sheet (All Single-Take)

1. **Cold open (`a1`)** — Arm completes bowl-on-plate; `VLA-JEPA 2.77B` and `95% 475 / 500` callouts ease in and clear before the 5.6 GB tower arcs into the 4 GB box and overflows.
2. **The bill & backbone swap (`a2`)** — Thermal receipt prints `5.6 GB` / `73 ms` on the left; an orange `drawPath3D` line guides the camera swoop right to the non-colliding backbone swap (`82` vs `31 / 100` pegboards), then sweeps the failed test away as the original returns with `NO RETRAINING`.
3. **Closed-loop eval & Truman Show reveal (`a3`)** — Hero table (Polaroid -> `VISION`, upright `INSTRUCTION` ticket -> `EMBEDDINGS`, 7 move cards, 280-step counter) sits inside 3 hinged pegboard studio flats; at 1:20 the back wall tips backward and side flats drop outward to expose kraft cross-bracing as the camera zooms up and back across all 500 instanced Forma arms (25 red failure flags).
4. **Anatomy & the free win (`a4`)** — Tower explodes with 5 overlay callouts; cutaway `4 GB` box slides in from off-screen; World Model (`-0.49B`) slides onto the mat; remaining 4 floors settle above the red `4 GB LIMIT` (`STILL OVER`).
5. **The cliff (`a5`)** — 4 towers compress `16 -> 8 -> 4 -> 3 -> 2` bits on cue while 3B1B success bars (`81`, `81`, `80`, `20 / 100`) and a teal-to-red cliff curve rise behind them.
6. **What the bits were holding (`a6`)** — Words stay `1.00` while picture similarity drops to `0.18` on rear conveyor belts; a red `drawPath3D` line leads the camera swoop forward to the blind arm closing on air (`BLIND TO BOWL 2-BIT`).
7. **The other cost (`a7`)** — Left-to-right 3-station glide: overhead dispatch gantry (`TINY JOBS 2x SLOWER`) -> orange connector -> rotating CUDA graph music-box roll (`1/4 TIME`) -> teal connector -> packed `1.5 GB` tower drops into the `4 GB` box while the arm finishes.
8. **The search (`a8`)** — Coding agents walk the search maze (`AGENT SEARCH` -> `WINNER` gold flag); a gold connector leads the swoop right to the winning recipe where World Model slides out and remaining floors thin to `~1 GB` (`-80%`).
9. **The cheat (`a9`)** — 3-station canvas: Tower-of-Hanoi floor-by-floor VRAM heist into `CPU RAM` (`SCORE 1.0` -> `COPIED BACK 5.60 GB`) -> red connector to dimmed `PROPOSAL.MD` confession highlight -> teal connector to dual scales (`BEFORE 0.00 GB` vs `AT PEAK CAUGHT`).
10. **Close (`a10`)** — Box flaps fold smoothly as the lid seals and tapes while the arm finishes the bowl task; closing summary card (`1.5 GB / ~1 GB` / `FITS 4 GB`).
