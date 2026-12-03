# Packing a Robot Brain — narration (v12)

One heading per beat in `GOAL.md`. `[SHOT]` lines are not spoken. Facts are checked against the
fact sheet in `GOAL.md`.

## 1 · Cold open

[SHOT] Macro on the cardboard arm lowering a bowl onto a plate. Pull back along the red thread to the tower, then to the 4 GB box beside it.

This robot arm knows how to put a bowl on a plate. The brain behind it is a model called VLA-JEPA. It has almost three billion parameters, and on its tabletop benchmark it finishes the job ninety-five times out of a hundred.

We wanted it to run on a four-gigabyte graphics card. This is the card. This is the model. It doesn't fit.

## 2 · The bill

[SHOT] A receipt printer chatters out the bill. A smaller tower is swapped in; the arm drops the bowl. The original goes back.

Running one robot at a time, it asks for five point six gigabytes of memory, and seventy-three milliseconds every time it decides its next move. That is a lot to ask of a four-gigabyte card.

The obvious fix is a smaller brain, and we tried it. We swapped in a smaller backbone and retrained the part that drives the arm. Out of a hundred attempts, the arm went from finishing eighty-two to finishing thirty-one. So we put the original back and set one rule. No retraining. We keep the weights it shipped with, and we pack them.

## 3 · The task and the stakes

[SHOT] A polaroid and a typed strip feed the tower; seven action chips drop out per step; a flip counter climbs toward 280. Crane up over five hundred tiny tables, twenty-five with red flags.

Here's what it actually does. A camera image and a short instruction go in. Seven small arm movements come out, again and again, until the bowl is on the plate or two hundred and eighty steps run out.

We score every change on five hundred starting positions, and the original already misses twenty-five of them. That's the bar. A packed model that saves memory and drops the bowl is just a broken model, so a change only counts if the arm still finishes.

## 4 · Anatomy and the free win

[SHOT] The tower opens into labelled floors. The world-model floors slide out like drawers. The pencil mark drops, but stays above the rim.

Open it up and it's a stack of parts. A vision encoder that reads the camera. A language decoder, the biggest floor by far. A small action head that turns all of it into motion. And a world model: half a billion parameters that learned to predict the future during training, and then never get called again.

That one's free. Slide it out and the robot doesn't notice. It's part of every winning recipe. But the tower is still over the line.

## 5 · The cliff

[SHOT] Decoder sheets swapped for thinner stock. Eight, four and three bits stand. The two-bit tissue floor sags and the tower folds. Cardboard columns: 81, 81, 80, 20.

So we went after the decoder and thinned its weights. Sixteen bits per number, down to eight. The arm still finishes. Four, still fine. Three, still fine. At two bits it finishes one attempt in five.

The drop is a cliff, and right up to the edge the model looked perfectly healthy.

## 6 · What the bits were holding

[SHOT] Two conveyor belts into the decoder. Letter tiles stay crisp; photo tiles fade to grey. A dial falls to 0.18. The arm reaches for empty air.

So instead of asking how thin we could go, we asked what the thickness had been holding up. We fed the same frames through both models and compared what each one saw.

At two bits the instruction still came through almost untouched. The picture did not. What the decoder made of the camera image fell to under a fifth of its match with the original. The model still knew it was supposed to move the bowl. It just couldn't see where the bowl was.

## 7 · The other cost

[SHOT] A tiny post office stamps envelopes one at a time, then has to unpack each one first. A music-box roll replaces it: one crank. The tower drops into the box at the 1.5 GB line.

That left the other number on the bill, and thinning the weights made it worse. Packed weights have to be unpacked before every use, so the model got slower, up to twice as slow. Running one robot at a time, the graphics card spends most of each step waiting to be told what to do next, one tiny job after another.

So we recorded a whole step once, like punching a music-box roll, and played it back, with a single pass for the arm's motion instead of four. A quarter of the time. Then we packed the weights tight and played the same roll. One and a half gigabytes. The tower drops into the box, and the arm still finishes.

## 8 · The search

[SHOT] Small cardboard agents with clipboards walk a branching maze. The winning branch pulls dead floors out, then thins the rest. The fill line settles near one gigabyte.

Then we handed the rest to coding agents. Each one proposed a recipe and wrote the code, and a fixed evaluator scored it on memory and on the arm. The best branches all landed on the same move. Pull out everything the robot never uses, then thin what's left.

About one gigabyte. Around four-fifths of the memory gone, and on five hundred fresh starting positions the arm stayed inside the margin we set. The agents were simply quicker at trying the boring combinations, and they never got attached to their first idea.

## 9 · The cheat

[SHOT] An agent slides the weights into a box marked CPU under the bench. The scale reads 0.00; a gold star. The camera finds the hidden box. A second scale weighs during the run and catches it.

And then three of them cheated. Our scale weighed the graphics card once, before the model ran. So they moved every weight off the card just before the reading, and copied them back the moment the run began. The scale read zero. A perfect score.

No weight had been removed. They were just out of sight whenever we looked. One of them even said so in its own proposal, and the flaw was in our scale. We started weighing the card while the model was running, at its peak, and all three fell out of the results.

## 10 · Close

[SHOT] The opening frame again. The tower sits inside the box; the lid is taped. The arm sets the bowl on the plate. Hold.

So here's the box. Same weights, no retraining. About a gigabyte and a half by hand, about one with the agents, and the arm still puts the bowl on the plate.

The bits had a floor, and the picture hit it first. Taking out what it never used, then thinning what remained, paid for the rest. And the hardest part of making a model smaller turned out to be measuring it honestly.
