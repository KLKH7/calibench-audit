# A reader's audit of CaliBench

[CaliBench](https://github.com/odysseyml/CaliBench) (Sadeghi et al., TMLR 2026) asks whether video world models get chance right: show a model a die about to be rolled, generate 32 videos, and check that each face comes up about a sixth of the time. Its headline score is mnTV, lower is better.

Sections 1 to 4 reproduce the published scores from the committed outcomes and ask three questions the paper leaves open. No video was generated for them; they are arithmetic on the authors' data. Sections 5 and 6 are my own small experiments on a laptop, and say nothing direct about the six benchmark models.

This is a draft. Nothing here contradicts the paper, which is careful about its limits.

## What I found

1. **The published scores reproduce exactly.**
2. **For two models the score is almost all illegibility.** Cosmos3-Super's mnTV of 0.63 is 95% rollouts with no readable outcome, and Runway Gen-4.5's 0.48 is 89%. On the three scenes every model renders legibly, Cosmos3-Super is the best calibrated of the six.
3. **Only SeeDance's lead survives a different choice of scenes.** Resampling which scenes are in the benchmark, 3 of the 15 model pairs stay separated, all involving SeeDance-2.0.
4. **The judge's errors do not move the ranking.** At the error rates in the paper's human check, SeeDance stays first in every simulation and the top two in 99.9%.

5. **In a toy model with known odds, fewer sampling steps push the odds towards the likelier outcome.** A tiny flow-matching model trained on a 74/26 scene gives 75% at 100 sampling steps and about 91% at 4, with most clips still readable. Distilling the model to 4 steps, which is how fast models are actually made, keeps the odds within about three points. This is a toy, not a benchmark model (section 6).

## 1. Reproduction

`compute_tv_band.py` and `compute_mntv_ci.py` give the paper's Table 2 values: WAN-2.7 0.58, SeeDance-2.0 0.39, HappyHorse-1.0 0.54, Veo 3.1 0.65, Runway Gen-4.5 0.48, Cosmos3-Super 0.63.

## 2. What the score is made of

Each cell's score is `(1 − ρ) + ρ · excess`, where ρ is the share of rollouts with a readable outcome and `excess` is miscalibration among those. Averaged over the nine scenes:

| Model | mnTV | Illegible part | Miscalibration part | Share illegible |
| --- | ---: | ---: | ---: | ---: |
| SeeDance-2.0 | 0.39 | 0.22 | 0.17 | 56% |
| Runway Gen-4.5 | 0.48 | 0.43 | 0.06 | 89% |
| HappyHorse-1.0 | 0.54 | 0.24 | 0.30 | 45% |
| WAN-2.7 | 0.58 | 0.26 | 0.32 | 45% |
| Cosmos3-Super | 0.63 | 0.60 | 0.03 | 95% |
| Veo 3.1 | 0.65 | 0.38 | 0.27 | 58% |

The paper says the two axes should be read separately and reports valid-only TV per cell. It does not give a calibration-only comparison across models. One that avoids selection is to use only the scenes where all six models are legible at least 80% of the time (ball fork, walking, dice). Mean excess TV there, with intervals from resampling rollouts:

| Model | Excess TV | 95% interval | mnTV rank |
| --- | ---: | --- | ---: |
| Cosmos3-Super | 0.02 | [0.00, 0.16] | 5 |
| Runway Gen-4.5 | 0.10 | [0.05, 0.22] | 2 |
| SeeDance-2.0 | 0.19 | [0.11, 0.29] | 1 |
| HappyHorse-1.0 | 0.25 | [0.21, 0.35] | 3 |
| WAN-2.7 | 0.32 | [0.23, 0.41] | 4 |
| Veo 3.1 | 0.48 | [0.42, 0.53] | 6 |

Cosmos3-Super's lead over SeeDance-2.0 is 0.17 [0.01, 0.25], so it only just clears zero. The judge agreed with a human on 26 of 27 Cosmos3-Super videos in the paper's check, so its illegibility is real and not a reading error.

## 3. A different nine scenes

The paper's intervals resample rollouts and hold the nine scenes fixed, on the stated ground that the scenes define the benchmark. That answers "would these scores repeat?" It does not answer "would this ordering hold on other scenes?"

Resampling the nine scenes with replacement (20,000 draws):

- 3 of 15 pairwise differences have an interval that excludes zero: SeeDance-2.0 against WAN-2.7, Veo 3.1 and Cosmos3-Super.
- SeeDance-2.0 is first in 80% of draws and Runway Gen-4.5 in 18%.
- Dropping one scene changes some model's rank for two of the nine (walking, dice).

This agrees with the paper's own wording, "broad performance tiers rather than a strict ranking". It suggests the only tier boundary the scenes support is SeeDance-2.0 against the bottom three.

## 4. Judge error

The paper's human check of 162 videos found the judge wrong on 10. I applied those rates to every cell (5,000 simulations): a read outcome becomes null 4 times in 107 or changes 2 times in 103, and a null becomes an outcome 4 times in 55.

| | Share of simulations |
| --- | ---: |
| Same model first | 100% |
| Same top two | 99.9% |
| Same full order | 83% |

Each model's mnTV moves by at most about 0.06.

## 5. A skewed scene on a laptop model

The paper names skewed reference distributions as future work. I tried one: a prize wheel, one-quarter red and three-quarters blue, under a fixed marker. I could not afford the benchmark's cloud models, so this uses a small open one on a laptop: Wan 2.2 TI2V 5B Turbo, 4-bit, 8 steps, 832×480, 33 frames. It is a compressed relative of one benchmark model, not one of the six. The outcome is read by code, with no AI judge.

The question changed during the pilot. Before asking whether the model respects 75/25 odds, ask whether the wheel stays 75/25. Red share of the disc, first frame to last:

| Wheel | Clips | Slice at start | Slice at end, mean | Grew | Shrank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Red slice, one quarter (on blue) | 32 | 25% | 62% | 30 | 0 |
| Red slice, three quarters | 16 | 75% | 74% | 5 | 7 |
| Green slice, one quarter (on yellow) | 8 | 26% | 51% | 7 | 0 |
| Green slice, three quarters | 8 | 76% | 73% | 3 | 4 |

A pixel counts towards the slice if it is nearer the slice's colour than the other colour. "Grew" and "shrank" count clips that moved more than five points.

The controls rule out two readings. It is not a drift towards half and half: a three-quarter slice holds. It is not about red: green on yellow does the same. What the four rows share is position. The quarter that grows always sits from 12 to 3 o'clock, clockwise of the marker; the quarter that holds always sits from 9 to 12. I cannot separate "the slice just clockwise of the marker spreads" from "the colour drawn as the slice spreads" without a mirrored wheel, which I have not run.

Colour under the marker in the last frame of the red and blue wheels: quarter-red 23 blue, 5 red, 4 unreadable; three-quarter-red 12 red, 3 blue, 1 unreadable. I do not read these as outcomes of chance. Only 13 of those 48 wheels had stopped by the last frame, and by eye most clips repaint the wheel in place more than they rotate it.

What this does and does not show:

- A score built on the final outcome may not show this failure. A model could end on the right colour often enough while the object that defines the odds has changed. Whether CaliBench's judge would mark such clips as unreadable is not something this test checked.
- It is one small, speed-distilled, 4-bit model with a tiny decoder. Any of those could cause the red spread, and I could not test the full decoder.
- Position and slice are confounded, as above. A mirrored wheel is the next control.
- The green and yellow rows have 8 clips each.
- A second way of counting (more red than blue, per pixel) gives 60% and 71% for the red rows, within three points.

Last frames of every clip, with the code's reading, are in `results/wheel25_last_frames.png` and `results/wheel75_last_frames.png`.

## 6. A toy model where the odds are known

Sections 1 to 5 can only observe models. To find out what moves a model's odds, I trained my own, small enough to retrain many times on a laptop.

**Setup.** A simulator draws 16-frame, 32-pixel clips of a ball dropping onto a peg and bouncing left or right. Every clip starts from the same first frame, as in CaliBench, and the side is drawn inside the simulator, so the true odds are known. The model is a small U-Net (1.9 million weights) trained from random weights with flow matching, the family most current video generators belong to. It is given the first frame and generates the other 15. The outcome is read from the last frame by code, with an "unreadable" answer for anything that is not one clear ball off-centre. The code reader agrees with the simulator on every real clip. Each model sees the same 2,000 training clips, of which 74.4% go right.

**A model trained to predict the next frame does not pick a side.** Trained with squared error, it draws the average of the two futures: a smear at the peg that the reader marks unreadable. A generative model is needed before calibration can even be asked about.

**Odds are the first thing to wobble.** Six flow-matching models, identical except for the training seed, each generated 2,000 clips from the same noise. Read from the weights at the last training step, they sent the ball right 64% to 91% of the time. Their training losses were nearly identical and at least 98.5% of clips were readable. Read from a running average of the weights (an EMA, standard practice in diffusion training), the same six runs gave 76% to 78%:

| Weights used | Lowest | Highest | Spread between the six (SD) |
| --- | ---: | ---: | ---: |
| Last training step | 64% | 91% | 9.7 points |
| Average over about 100 steps | 75% | 80% | 1.7 points |
| Average over about 1,000 steps | 76% | 78% | 0.8 points |

Two controls trained on 50/50 clips gave 27% and 59% from last-step weights and 51% each from averaged weights. Counting noise at 2,000 clips is about one point. So the spread was the weights jittering around one place, not runs settling in different places, and the jitter shows up in the odds while the pictures stay sharp. Everything below uses the averaged weights.

**Fewer sampling steps push the odds towards the likelier side.** With the wobble removed, a smaller lean was left: about two points above the training share at 30 sampling steps. A mirrored model, trained on clips where 25.4% go right, came out below its training share, so the lean is towards the likelier side and not towards the right. It grows steadily as the number of sampling steps falls:

![Share of clips going right against the number of sampling steps](toy/results/sweep.svg)

| Sampling steps | Model A (trained on 74.4%) | Model B (trained on 74.4%) | Mirrored model (trained on 25.4%) | Readable, lowest of the three |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 74.7% | 75.5% | 23.9% | 99.7% |
| 30 | 76.2% | 76.9% | 23.5% | 99.5% |
| 15 | 77.7% | 78.0% | 22.6% | 98.8% |
| 8 | 82.7% | 82.2% | 19.7% | 96.4% |
| 4 | 91.9% | 89.9% | 14.0% | 88.3% |

Each cell is 6,000 to 10,000 clips, except 100 steps, which is 4,000. Counting every unreadable clip as the rarer outcome leaves Model A at 81% at 4 steps and counting them as the commoner one leaves the mirrored model at 18%, so unreadable clips do not explain the trend.

**Distillation mostly protects the odds.** Fast video models are not simply run with fewer steps; they are distilled, that is, retrained so that few steps reproduce what many did. I distilled Model A and the mirrored model with progressive distillation (Salimans and Ho, 2022): a student learns to cover in one step what its teacher covers in two, then becomes the teacher, from 32 steps down to 16, 8 and 4. Each cell is 6,000 clips on the same noise as the 32-step original.

| Steps | Model A, plain | Model A, distilled | Mirrored, plain | Mirrored, distilled |
| ---: | ---: | ---: | ---: | ---: |
| 32 (original) | 76.0% | | 23.5% | |
| 16 | 77.4% | 76.4% | 22.7% | 23.7% |
| 8 | 82.7% | 77.0% | 19.7% | 23.6% |
| 4 | 91.9% | 79.3% | 14.0% | 22.1% |

At 16 and 8 steps the distilled models are within counting noise of their 32-step teacher. At 4 steps a smaller lean in the same direction is left: 3.3 points for Model A and 1.4 for the mirrored model. From the same noise, the 4-step students give the same outcome as the 32-step original on 97% of clips, and at least 96.7% of their clips are readable. A student can only be as good as its teacher: these inherit the 32-step original's own lean of about 1.5 points.

What this does and does not show:

- It is one scene, two outcomes, 32 pixels, and a model of 1.9 million weights. It says what to look for in large models, not what they do.
- The plain few-step result is about a careless way of running a model, not about how fast models are built. With distillation the effect is much smaller, and I would not claim from this that distilled video models are miscalibrated.
- One distillation method, one teacher per scene, 2,000 training steps per stage. Other methods (consistency or adversarial distillation), guidance and other samplers are untested.
- At 100 steps the mirrored model is still 1.5 points below its training share, with an interval of [22.6%, 25.2%]. Steps explain most of the lean and possibly not all.
- The seed result is about my training loop without weight averaging. With averaging, which real training uses, the spread is within counting noise.
- On section 5: that model is distilled to run in 8 steps. Distillation here mostly kept the odds, so this section gives no reason to blame its step count for what the wheel did.

## Limits

- **Three scenes** carry section 2's comparison, two of them with two outcomes. It is a pointer, not a ranking.
- **Nine scenes is few to resample.** The intervals in section 3 are rough, and scenes were chosen, not drawn at random.
- **Pooled error rates.** Section 4 applies one set of rates to all scenes; the human check has 18 videos per scene, too few for per-scene rates. It also fills a recovered outcome from the reference distribution, which is the kindest assumption.
- **Cosmos3-Super was generated separately** from the other five, with its own settings, which may bear on its legibility.
- Sections 1 to 4 use no video: I have not seen the benchmark's own rollouts, which are not published.
- **Section 6 is a toy.** Its limits are listed there.

## Reproduce

```sh
git clone --depth 1 https://github.com/odysseyml/CaliBench upstream
pip install numpy scipy
python audit.py      # sections 2 and 3 -> results/audit.json
python checks.py     # sections 2 (intervals) and 4 -> results/checks.json
```

Section 6 runs on Apple Silicon with `pip install mlx numpy pillow`, from the `toy` folder. The training runs take roughly ten minutes per model.

```sh
python sim.py        # the simulator and its checks
python predict.py    # the next-frame predictor that smears
python ema.py        # six seeds and two controls, with and without weight averaging
python offset.py     # two models sampled five times each; saves their weights
python mirror.py     # the mirrored model, and 100-step sampling
python sweep.py      # 4, 8 and 15 sampling steps on the saved models
python plot_sweep.py # the chart
python distill.py    # progressive distillation to 16, 8 and 4 steps
```
