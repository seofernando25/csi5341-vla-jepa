# Visual Design & Codebase Organization (`video/`)

Visual direction, rendering invariants, and scene-by-scene structure for **"Packing a Robot Brain"** (CSI 5341 presentation film, `https://brain.ohrats.party/`).

## 1. Visual Language: Spotlight Diorama + Borderless Apple Keynote

- **Physical world**: Dark-slate spotlight workshop (`workshop.js`, `#252d30` pegboard, low ambient fill, warm key sun, strong vignette) with Forma GLB props (`arm_base`, `arm_joint`, `arm_hand`, `bowl`, `plate`, `spool`, `monitor`, `pliers`), PBR-lite lighting, 2048 shadow map, and HDR post-processing (bloom, SSAO, DOF, ACES, film grain).
- **Information layer (WebGL2 post-FX overlay pass)**: Explanatory typography, leader lines, rim lines, and graph curves render via `node.overlay = true` **after** `post.finish()` with `gl.clear(gl.DEPTH_BUFFER_BIT)` and shadowless lighting (`gl.js`).
  - **Borderless, keyword-only typography**: `calloutCard(title, sub, { accent, badge, w, h, cw })` renders luminous off-white (`#faf7f0`) `Space Grotesk` display type + soft dark drop-shadow halos + bright accent `IBM Plex Mono` numbers directly over the scene — **no opaque cards, no paper boxes, no colored side borders**.
  - **Minimal copy**: narration speaks over the visuals; keep callouts to keywords and numbers (`<= 3` words per subtitle, enforced by `tools/audit_text.py`).
  - **Banned characters**: zero emojis (use monochrome SVG), zero middle dots (`·`), zero Unicode minus (`−`) in stencil/mono text.
  - **Responsive framing**: when `aspect < 16/9`, `gl.js` widens vertical FOV to preserve 16:9 horizontal framing with **no black bars** and no cropped edges.

## 2. Engineering & Geometry Invariants

| Invariant | Value / Rule | Why |
|---|---|---|
| Cutting mat top | `y = 0.006` (`workshop.js`) | Anything resting on the mat must sit at `y >= 0.008` (props/floors) or `y >= 0.012` (boxes/towers) to avoid z-fighting. |
| Large grids (`a3b`) | `workshop({ w: 12, d: 9, mat: false, props: false })` | Prevents the cutting mat from z-fighting with tiles and stops pliers/monitors from poking through the 500-table grid. |
| Mass instancing | `assetParts(name)` + `assetBatch()` (`glb.js`, `extras.js`) | Renders all 500 miniature Forma arms, plates, and bowls in instanced WebGL2 draw calls; static parts populate once. |
| Continuous takes | Prefer one continuous `aN()` over mid-sentence jump cuts | Eliminates jarring pops when the same prop (e.g., the model tower in Beats 4 & 5) evolves through an argument. |
| Zero splash cover | No `#start` overlay in `index.html` | Page opens directly on frame 0 (or restored `vla-dev` timestamp on hot reload). |
| Live auto-sync | Mutagen session `vla-site` (`video/site` <-> `coolify:/data/vla-brain/site`) | Required while editing; verify via `mutagen sync list` and preview at `https://brain.ohrats.party/?dev=1`. |

## 3. Codebase Map (`video/site/js/`)

| File | Responsibility |
|---|---|
| `gl.js`, `post.js`, `node.js`, `math.js`, `geom.js` | Custom WebGL2 renderer (shadow pass, HDR solid + sprite passes, post-FX chain, post-FX `overlay` pass), scene graph (`Node`, `Batch`), math and primitive geometry. |
| `glb.js` | Forma GLB loader (`loadAssets`, `asset`, `assetParts`). |
| `workshop.js` | Plywood bench, cutting mat (`mat` toggle), pegboard shelves, background monitors/pliers (`props` toggle). |
| `props.js` | Reusable diorama props (`tower`, `setThin`, `shippingBox`, `arm`, `bowl`, `plate`, `receipt`, `moveCard`, `polaroid`) and archival `calloutCard` / `label` builders. |
| `extras.js` | Specialized props: `pegboard`, `kitchenScale`, `agent`, `flag`, `belt`, `tile`, `dial`, `envelope`, and instanced 500-table `field`. |
| `stage.js` | Lighting moods (`warm`/`cold`), `LAYOUT`, `GB` height unit, `task()` bowl-on-plate animation, monotone Hermite camera `path()`. |
| `scenes_a.js` | Beats 1–3 (`a1`, `a2a`/`a2b`, `a3a`/`a3b`). |
| `scenes_b.js` | Beats 4–6 (`a4` one-take anatomy + free win, `a5` one-take 3B1B precision cliff, `a6a`/`a6b` representation breakdown). |
| `scenes_c.js` | Beats 7–10 (`a7a`/`a7b`/`a7c` dispatch gantry, CUDA graph roll, 1.5 GB fit; `a8a`/`a8b` agent search; `a9a`/`a9b` VRAM cheat & peak scale; `a10` close). |
| `player.js`, `main.js` | Audio-driven clock, UI controls, captions, volume persistence, presenter `/__sync`, hot-reload state restore. |

## 4. Beat-by-Beat Director's Sheet

1. **Cold open (`a1`)** — Arm completes bowl-on-plate; 5.6 GB tower towers over the 4 GB box.
2. **The bill & backbone swap (`a2a`, `a2b`)** — Thermal receipt prints `5.6 GB` / `73 ms`; smaller backbone drops the bowl (`82` vs `31 / 100`).
3. **Closed-loop eval (`a3a`, `a3b`)** — 7-action chunks up to 280 steps; camera pulls back across 500 instanced Forma arms (25 red failure flags).
4. **Anatomy & the free win (`a4`, one take)** — Tower explodes with 5 overlay callouts; cutaway `4 GB` box slides in; World Model (`-0.49B`) slides onto the mat; remaining 4 floors settle above the red `4 GB LIMIT` (`STILL OVER`).
5. **The cliff (`a5`, one take)** — 4 towers compress `16 -> 8 -> 4 -> 3 -> 2` bits on cue while 3B1B success bars (`81`, `81`, `80`, `20 / 100`) and a teal-to-red cliff curve rise behind them.
6. **What the bits were holding (`a6a`, `a6b`)** — Words stay `1.00` while picture similarity drops to `0.18`; arm closes on air (`CAN'T SEE THE BOWL`).
7. **The other cost (`a7a`, `a7b`, `a7c`)** — Overhead dispatch gantry stamps one tiny job packet at a time while `GPU IDLE` waits (`2x SLOWER`); rotating music-box roll replays CUDA graph in `1/4 TIME`; packed `1.5 GB` tower drops far under the `4 GB` rim.
8. **The search (`a8a`, `a8b`)** — Agents walk the search maze (`AGENT SEARCH` -> `WINNING BRANCH`); World Model slides out and remaining floors thin to `ABOUT 1 GB` (`-80%`).
9. **The cheat (`a9a`, `a9b`)** — Cheating agent stashes weights in `CPU RAM` (`OFF THE GPU`) so `GPU VRAM` reads `0.00 GB`; dual-scale reveal (`BEFORE THE RUN` vs `PEAK, WHILE RUNNING`) catches all three.
10. **Close (`a10`)** — Packed box seals and tapes while the arm finishes the bowl task; closing summary card (`1.5 GB by hand · ~1 GB by agents · FITS 4 GB`).
