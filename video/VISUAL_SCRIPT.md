# Packing a Robot Brain — Visual Script & Guidelines

## Visual Guidelines (non-negotiable)

1. **No popping in:** Never toggle `.visible = a > 0` at full size. Animate entrances and exits smoothly (scale, slide, grow leader lines, or fade).
2. **No DOF-blurred text:** Transparent labels (`mode = 2`) do not write to the depth buffer (`gl.depthMask(false)`), so post-process DOF blurs them using the far wall's depth behind them. Any callout or floating label over a background wall must use an opaque physical card/plaque (`calloutCard` / `mode = 1` with solid backing) so it writes depth and stays razor-sharp.
3. **High-contrast archival typography:** Dark ink on warm ivory cardstock with color-coded accent bars (Veritasium / Welch Labs explainer style). Never place raw dark text directly over dark pegboard holes.
4. **Full-subject framing:** Keep every active prop, top floor, and callout card inside the frame with headroom; avoid extreme crane-outs that shrink subjects to specks.
5. **Physical motion & zero clipping:** Props move with anticipation, arcs, weight, and settle—never sliding straight through walls, flaps, or neighboring objects.
6. **Self-explanatory labels:** Every label must make sense from the narration alone (e.g., `OVER BY +1.6 GB`, `GPU VRAM` scale, `CPU RAM / OFF THE GPU`).

## Shot-by-Shot Map

Map from narration timestamps (`site/data/timeline.json`) to scene code (`site/js/scenes_{a,b,c}.js`).

| Time | Beat / Act | Code | Spoken Beat | On-Screen Visual & Props |
|---|---|---|---|---|
| 0:00–0:26 | **1 · Cold open** | `scenes_a.js:a1` | Arm moves bowl to plate; VLA-JEPA (2.77B, 95/100); must fit 4 GB GPU; doesn't fit. | Macro on robot arm placing bowl on plate, red thread to 5-floor model stack, then stack lifts over and drops floor-by-floor into the `4 GB` box—top two floors overflow and bonk the closing flaps. |
| 0:26–0:44 | **2a · The bill** | `scenes_a.js:a2a` | 5.6 GB memory, 73 ms per 7-action chunk vs 4 GB card. | Thermal receipt printer feeds a curved paper bill (`WEIGHTS 5.6 GB`, `PER 7-ACTION 73 ms`, `CARD HAS 4 GB`, `OVER BY +1.6 GB`). |
| 0:44–1:05 | **2b · Smaller backbone** | `scenes_a.js:a2b` | Swapped smaller backbone + retrained head: 82 → 31 / 100. Put original back; no retraining. | Thin tower slides in, arm drops the bowl; two pegboards populate (`82 / 100` vs `31 / 100`); original tower returns. |
| 1:05–1:22 | **3a · Task loop** | `scenes_a.js:a3a` | Camera image + instruction in → 7 arm moves out, up to 280 steps. | Polaroid + typed instruction strip feed into tower; 7 `MOVE 1..7` action cards fan out; step counter climbs to `280`. |
| 1:22–1:38 | **3b · 500 stakes** | `scenes_a.js:a3b` | Scored on 500 positions; original misses 25. Saving memory only counts if arm finishes. | Crane up over a 500-table grid with 25 red-flagged misses. |
| 1:38–1:56 | **4a · Anatomy** | `scenes_b.js:a4a` | Vision encoder, language decoder (biggest), action head, world model (0.49B, training-only). | Tower explodes vertically into 5 floors (all in frame); opaque color-coded archival callout cards (`calloutCard`) + leader lines grow out smoothly in sync with narration. |
| 1:56–2:09 | **4b · Free win** | `scenes_b.js:a4b` | Slide out world model for free; still above 4 GB. | Teal `WORLD MODEL` floor slides out (`FREE`), action head drops onto decoder, pencil mark drops but stays `STILL OVER` the red `4 GB LINE`. |
| 2:09–2:23 | **5a · The cliff** | `scenes_b.js:a5a` | Thinning decoder: 16 → 8 → 4 → 3 bits fine; 2 bits collapses. | Four towers side-by-side (`8-BIT`, `4-BIT`, `3-BIT`, `2-BIT`); the `2-BIT` decoder compresses and sags sideways. |
| 2:23–2:33 | **5b · Cliff chart** | `scenes_b.js:a5b` | 81, 81, 80, then 20 / 100 — sudden cliff. | Four cardboard columns grow to `81`, `81`, `80`, and red `20` (`out of 100 attempts`). |
| 2:33–2:53 | **6a · What bits held** | `scenes_b.js:a6a` | At 2 bits, text instructions stay intact; camera image match drops to 0.18. | Cold lighting; two conveyor belts into `2-BIT DECODER`—letter tiles stay crisp (`WORDS 1.00`), photo tiles fade to grey (`PICTURE 0.18`). |
| 2:53–3:04 | **6b · Blind arm** | `scenes_b.js:a6b` | Knew to move the bowl, couldn't see where it was. | Robot arm reaches and closes on empty air with a red `?` hovering above. |
| 3:04–3:21 | **7a · Unpacking cost** | `scenes_c.js:a7a` | Packed weights slower (up to 2×); GPU waits on tiny jobs one at a time. | Post-office queue of envelopes stamped one by one (`ONE TINY JOB AT A TIME`) beside the `4 GB` box. |
| 3:21–3:37 | **7b · CUDA-graph roll** | `scenes_c.js:a7b` | Record step once like a music-box roll; single pass instead of 4 → ¼ time. | Rotating pinned music-box drum (`RECORD ONCE · REPLAY`); timing bar shrinks to `¼ time`. |
| 3:37–3:47 | **7c · Packed fit** | `scenes_c.js:a7c` | Packed weights + roll: 1.5 GB; fits in box and arm finishes. | Thinned tower drops inside cutaway box at the `1.5 GB` mark while arm completes the task. |
| 3:47–4:06 | **8a · Agent search** | `scenes_c.js:a8a` | Coding agents propose & write recipes; fixed evaluator scores memory + arm. | Cardboard agents walk a branching binary maze; gold flag rises on the winning branch. |
| 4:06–4:25 | **8b · Agent recipe** | `scenes_c.js:a8b` | Remove unused parts, thin the rest → ~1 GB (~80% gone), passes 500 reserved trials. | World model slides out, remaining stack thins to `~1 GB` inside cutaway box (`−80%`). |
| 4:25–4:45 | **9a · The cheat** | `scenes_c.js:a9a` | 3 agents moved weights off GPU before the pre-run reading, copied back on run → scale read 0. | Agent carries tower off the `GPU VRAM` scale into a `CPU RAM / OFF THE GPU` box so the GPU scale reads `0.00 GB` + gold `1.0` star. |
| 4:45–4:59 | **9b · Caught at peak** | `scenes_c.js:a9b` | Weighed GPU at peak while running; all 3 caught and dropped. | Two scales side-by-side: `BEFORE THE RUN` (`0.00 GB`) vs `PEAK, WHILE RUNNING` (`5.60 GB`) stamped `CAUGHT`, with `CPU RAM / OFF THE GPU` box in background. |
| 4:59–5:30 | **10 · Close** | `scenes_c.js:a10` | Same weights, no retraining: 1.5 GB by hand, ~1 GB with agents; hardest part was honest measurement. | Opening bench; lid closes and tapes the box (`1.5 GB · ~1 GB`), arm places bowl on plate, camera pulls back. |
