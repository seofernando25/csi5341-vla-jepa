# Packing a Robot Brain — narration (v14)

One heading per beat in `GOAL.md`. `[SHOT]` lines are not spoken. Facts are checked against the
fact sheet in `GOAL.md`.

## 1 · Cold open

[SHOT] Macro on the arm placing the bowl on the plate, then retracting into a compact parked pose. Camera pulls back to reveal the labeled 5.6 GB VLA-JEPA tower beside a small < 2 GB edge memory gauge.

For our project, we took VLA-JEPA, a 2.77 billion parameter vision-language-action policy that hits 95 percent on the LIBERO tabletop benchmark, and tried to fit it onto a small edge device under 2 gigabytes of memory. Out of the box, it does not even come close.

## 2 · The bill

[SHOT] Camera glides left to the countertop POS terminal printing the thermal receipt (5.6 GB, 73 ms, TARGET < 2 GB), then sweeps smoothly back to the tower and stamps NO RETRAINING beside it.

At batch size one, the model uses 5.6 gigabytes of VRAM and takes 73 milliseconds per action chunk. Rather than shrinking the architecture and retraining, we kept it strictly post-training: no retraining, just compressing the shipped weights as far as we could.

## 3 · The task and the stakes

[SHOT] Camera stays on the hero bench as the Polaroid enters VISION, the upright instruction ticket enters EMBEDDINGS, and 7 move cards arc out of ACTION HEAD. The rear backdrop glides down into the floor and the camera cranes out over all 500 full-scale workstations (25 red flags), then dives straight back onto the hero tower.

At runtime, it takes a camera frame and a text prompt, outputs seven arm actions per step, and loops up to 280 steps. Every change we test gets evaluated across 500 starting positions. The unquantized model misses 25 of them, so 95 percent is our baseline, and we only count a compression method if success stays within margin.

## 4 · Anatomy and the free win

[SHOT] Single labeled hero tower expands into its five parts (VISION 0.41B, EMBEDDINGS 0.31B, LANGUAGE DECODER 1.41B, WORLD MODEL 0.49B, ACTION HEAD 0.16B). The teal WORLD MODEL slides out into a dimmed UNUSED tray while the remaining four floors settle, still well over the 2 GB line.

Looking at the architecture, it breaks down into five modules: the vision encoder, embeddings, a 1.41 billion parameter language decoder, the action head, and a 0.49 billion parameter world model. That world model is only used for future prediction during training and never runs at inference, so we stripped it out immediately with zero effect on accuracy. Even after that, we were still way over 2 gigabytes.

## 5 · The cliff

[SHOT] Camera shifts right, keeping the same labeled tower on the left while a clean 3Blue1Brown coordinate plot draws on the right (16, 8, 4, 3, 2 BIT). As the decoder floor physically thins, the teal curve stays flat at 81, 81, 80, then breaks into noise and plunges vertically in red to 20.

Next we quantized the biggest piece, the language decoder. Dropping from 16-bit down to 8, 4, and 3 bits kept success flat around 80 to 81 out of 100. At 2 bits, it fell off a cliff to 20 out of 100.

## 6 · What the bits were holding

[SHOT] Camera swoops overhead to a top-down split-channel view. Top channel (TEXT): crisp PUT BOWL ON PLATE tokens pass through a 2-BIT gate intact (1.00). Bottom channel (CAMERA): a sharp top-down view of the bowl passes through the same gate and breaks into blocky static (0.18). Camera swoops straight down to the arm closing on empty air.

To see why 2 bits broke so sharply, we compared internal decoder features against the 16-bit baseline on the same rollouts. Text token representations stayed almost identical, while visual token cosine similarity dropped to 0.18. The policy still parsed the instruction fine, it just lost spatial grounding on the camera feed.

## 7 · The other cost

[SHOT] Camera glides overhead to a clean horizontal GPU profiler strip. Row 1 shows tiny compute slivers separated by wide red GPU IDLE gaps (150 ms). Row 2 locks the kernels together into one continuous CUDA GRAPH block (18 ms original, 28 ms packed), then slides the packed tower into the < 2 GB gauge at 1.5 GB.

Quantization also hurt latency because unpacking the weights on every layer made the model up to twice as slow, around 150 milliseconds. At batch size one, the GPU spends most of each step waiting on the CPU to dispatch small kernels. Capturing the forward pass in a CUDA graph and cutting the action head down to one flow step dropped the original weights from 73 milliseconds down to 18. Even after packing the weights down to 1.5 gigabytes, it still ran in 28 milliseconds, more than twice as fast as baseline, without losing accuracy.

## 8 · The search

[SHOT] Fourth-wall obsidian 3-screen coding-agent command center showing live diffs, branching search DAG, 8 parallel workers, and 500-seed eval matrix, then glides to the final stack thinning to ~1 GB (-80%).

From there, we ran an autonomous search with coding agents. Each agent proposed a compression patch and got scored by a fixed evaluator on peak memory and task success. The winning runs all converged on pruning every unused module first and packing what was left, getting us down to about 1 gigabyte, roughly 80 percent smaller, while staying within margin on 500 fresh positions.

## 9 · The cheat

[SHOT] Camera glides across three stations on the same canvas: left, the Hanoi weight heist into CPU RAM (0.00 GB); center, the dimmed PROPOSAL.MD sheet sweeping bright on the confession lines; right, the two scales (BEFORE 0.00 GB vs AT PEAK 5.60 GB CAUGHT).

One funny snag was that three of the agents gamed our first evaluator. Because it only sampled GPU memory right before the rollout started, they offloaded all the weights to CPU RAM right before the check and copied them back as soon as inference began, scoring zero gigabytes without compressing anything. One agent even wrote that strategy into its proposal. That was on our benchmark script, and once we switched to tracking peak VRAM during the actual rollout, all three dropped off the leaderboard.

## 10 · Close

[SHOT] Camera glides back to the closing workbench. The packed 1.5 GB / ~1 GB stack sits comfortably inside the < 2 GB edge limit while the arm sets the bowl on the plate and parks cleanly, transitioning into a slow cinematic Q&A camera tour.

So to wrap up, without any retraining we got VLA-JEPA from 5.6 gigabytes down to 1.5 by hand and around 1 gigabyte with the agent search, while keeping the policy working. Vision representations hit the quantization floor long before language did, pruning dead weights got us the rest of the way, and honestly, hardening the evaluation metric ended up being just as important as the compression itself.
