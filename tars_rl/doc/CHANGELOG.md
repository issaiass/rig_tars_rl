# Changelog: RL walkthrough and its figures

Uncommitted working-tree changes made in this session. Commit them yourself after review.

## Figures

- **Figure numbers.** Every figure image in `rl_walkthrough.md` now carries the number of its caption (for example "Figure 2.3"). Numbers come from one table in the figure runner, built from the caption numbers in the doc.
  - 54 figures were checked against the generator logs.
  - Figures drawn by scripts were regenerated. Figures that are PIL strips (the simulator renders) received a small "Figure N.M" label in the top-right corner.
  - `rl_p1_fx_actor.png` (1.4) and `rl_p1_fx_critic.png` (1.5) have no generator in the scratchpad. Their number was added as a label on the existing image.
  - `rl_p2_actions.png` is not referenced by the doc and was left untouched.
- **Regenerated titles.** Titles that carried the wrong number were corrected: 1.3, 1.6, 2.1, 2.5, 2.6, 3.2, 3.4, 4.2, 4.4, 10.1 and others.
- **Fixed in the figures:**
  - Figure 10.7: two incomplete panel titles completed ("...must be above", "...gyro norm must be below (rad/s)").
  - Figure 11.2: the CMA-ES loop arrow pointed the wrong way. It now returns from the update step to sampling, and a separate arrow leads to the final step.
  - Figure 10.1: two pin labels overlapped box edges and were moved.
  - Figure 2.3: the added number overlapped the first plot title. It now sits on that title.
- **Simulator facts re-checked in the figures:** the hip-step strip (3.5), the lean starts (7.2b) and the evaluation counts (7.1) were checked against the simulator and the evaluation summary.

## Text

- **Figure 3.5.** The caption and alt text had the wrong hip values. Measured: 0.40 rad on the first decision, 0.56 to 0.67 rad after that, reaching the 2.4 rad clamp at decision 5.
- **Figure 2.4.** The caption said the frames are "what a camera would see". They are simulator renders, and the policy never receives images.
- **Figure 7.2b and the random start in 7.x.** The lean starts are set at 25° to 70°, but the 150-step settle in `reset()` (`sim/tars_env.py`, line 321) lets them fall flat. The caption and the text now say so.
- **Dollar prices.** Five prices in the cloud-pricing text were escaped (`\$`), so a renderer cannot read them as a maths span.
- **Four code boxes** added, each quoting the repository code at commit f883830 and explaining it in plain words: the reward (4.2), the PPO update (5.4), one decision from IMU to servo (10.4), and the supervisor's fall test and get-up choice (10.9).
- **Appendix C** added: short answers to all checkpoint sets and the open exercises.

## Verified

- Static LaTeX check: `$` delimiters balance on every non-code line. This is a text check only. The maths was not rendered in a viewer.
- Figures reviewed by eye after regeneration: all of Parts 0 to 12 that are referenced by the doc, except the small label overlaps listed below.

## Open

- **Maths rendering.** Not checked in a Markdown viewer.
- **Label overlaps, not fixed:**
  - Figure 10.3: "(per getup mode)" and "still, keyframe attempt" overlap arrows, and the dashed "GETUP1 not up after 8 s" arrow ends beside FALLEN rather than on it.
  - Figure 6.2: the "nan" note sits on the return curve.
  - Figure 7.3: the "weak" label touches the grey bar.
- **Figure 10.3 timeout.** The "8 s" GETUP1 timeout in the label was not checked against `tars_ctrl.c`.
- **Appendix C, Part 10, item 10.** The side-lying exit rule is still unverified.
- **Figures 1.4 and 1.5.** Labels only, because the generator is missing.
