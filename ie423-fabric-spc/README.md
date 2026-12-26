# IE 423 Fall 2026 · Group 01 · Control charts on fabric frames

## What the method does

`main.py` flags the pixels of a frame that belong to a defect, using control charts. Every step is a course method.

1. **Measurement.** Each pixel becomes one gray value, $Y = 0.299R + 0.587G + 0.114B$.
2. **Autocorrelation.** The weave makes a pixel depend on the pixels just before it in its row, the order in which the line-scan camera reads it. We fit an **AR(6) model along each row** by least squares on the frame in hand, refit it once without residuals beyond $3s_e$, and chart the **residuals** $e_t$.
3. **Five moving-window charts**, with one subgroup centred on every pixel:

   | chart | statistic | window | aimed at |
   |---|---|---|---|
   | S  | $\ln s^2$ of $e$ | 7×7 | dots, lumps, snags, smudges |
   | XM | mean of $Y$ | 11×11 | holes, small blobs |
   | XL | mean of $Y$ | 25×25 | stains, soft patches |
   | LH | mean of $e$ | 3×31 (stretch of rows) | horizontal lines, rows of dots |
   | LV | mean of $e$ | 31×3 (stretch of columns) | vertical lines |

4. **Standardised charts.** Every frame is a different piece of cloth, like a different part in a short production run. Each chart is therefore standardised with the frame's own mean and SD, both revised twice without points beyond 3 SD.
5. **Frame edges.** Treated like the start of a moving-average chart. A window at the border, or touching the first 6 pixels of a row (which have no AR residual), holds only $k < n$ real observations. It averages those only, and its $z$ is scaled by $\sqrt{k/n}$, because its spread is $\sigma/\sqrt{k}$. Windows with fewer than $n/4$ observations are not charted.
6. **Limits from the clean frames.** Design target: **$\alpha$ = 0.05 per clean frame** (ARL₀ = 20 frames). With five charts, $\alpha = 1-\prod(1-\alpha_c)$ gives $\alpha_c = 0.0102$. For every frame labelled "no defect" we record $M_c = \max|z|$. The action limit is a one-sided prediction limit on $\ln M$ from the $m$ clean frames, $L_c = \exp\big(\overline{\ln M} + t_{\alpha_c,\,m-1}\sqrt{1+1/m}\; s_{\ln M}\big)$.
7. **Flags.** A pixel beyond $L_c$ starts a signal. Pixels within the chart's window stay flagged while $|z| \ge \tfrac23 L_c$ (warning limit). Line-chart flags are kept only where the pixel's own 3×3 residual subgroup is also beyond 2σ. The returned matrix is the union over the five charts.

**On the frames we hold** (252 frames: 63 no defect, 189 defect). Leave-one-out over the 63 clean frames gives 5 of 63 flagged (7.9% against the designed 5%), and all 189 defective frames are flagged. Replaying rounds 1–6, each with only the frames known before it, gives 6 of 54 clean frames flagged (0 of 27 in rounds 4–6) and 162 of 162 defective frames flagged.

## How to run it

The course system calls `run(known_frames, known_labels, unseen_frame)` once per frame and receives a 256×256 0/1 matrix. Allowed packages: numpy and scipy only.

To run it locally exactly as the course does, with Docker Desktop running and the self-check kit next to this repository:

```bash
docker build -t ie423-runner ../project-self-check-kit/image/
python ../project-self-check-kit/selfcheck.py --repo .
```

The final version gives **WORKING** (252 frames in about 43 s, limit 120 s).

## AI Use Note

- **Tools used.** Claude Code (Anthropic, model Claude Opus 5.5) in the Claude desktop app.
- **What we asked.**
  - To read the project brief and the self-check kit, explain the problem, and propose a method using only course methods.
  - To write `main.py` and a study notebook explaining every step with the math.
  - After the round feedback said the first version used methods outside the course, to rebuild it using only methods on the course formula sheet.
- **What we changed.**
  - Version 1 (16 Nov) used a 2-D autoregressive model with 120 neighbour terms, blob counting and an extrapolated tail fit for the limits. The automated review rejected it in every round.
  - Version 2 (4 Dec) replaces these with formula-sheet methods: an AR(p) model along rows, standardised charts, individuals-chart limits on the frame maximum, the $1-\prod(1-\alpha_c)$ rule for several charts, and warning and action limits.
  - We also removed vertical "comb" artefacts on rows of dots by requiring local residual evidence for line-chart flags.
  - Version 2.1 (4 Dec): we found that most false alarms and the largest clean-frame values sat at the frame edges. That is an artefact of the window and AR start-up. We now treat edge windows like the start of a moving-average chart and use a prediction limit for the limits estimated from $m$ clean frames.
  - We reviewed and accepted each design choice: the AR order, the window sizes and $\alpha = 0.05$.
- **What we verified.**
  - The self-check kit gives WORKING on all 252 frames.
  - We replayed rounds 1–6 and compared false alarms on clean frames with the designed $\alpha$, and detections on defective frames.
  - We inspected the flagged masks visually on every round's frames.
  - We checked that every step maps to a course topic.
