# TARS Reinforcement Learning Walkthrough

<details open>
<summary> <b>About this document</b></summary>

This document explains, step by step, how the reinforcement learning (RL) code in `tars_rl/` works, and how to use it to train a new policy. It is written for a reader who knows computer science, machine learning, embedded systems, and control, but has not read this repository before.

The parts are taken one at a time, in order:

- **Part 0:** start here: the robot, the words, the setup, the Python versions, three checks that need no training, and a one-page primer on networks and probability.
- **Part 1:** the existing pipeline, using the trained get-up policy as the example.
- Part 2: the observation vector in detail.
- Part 3: the action vector and the servo model.
- Part 4: the reward function.
- Part 5: PPO, line by line.
- Part 6: training runs, logs, debugging, and a worked example of one change, measured end to end.
- Part 7: evaluation against the baseline, and what the simulator still leaves out.
- Part 8: export to the firmware and hardware deployment.
- Part 9: cloud training (Hugging Face).
- Part 10: the firmware: pins, tasks, the call chain, servo mapping, calibration, the supervisor's states, operating modes, the get-up's finishing stages and side-lying escape, the network's input on the robot, the thresholds, diagnosing a failed get-up, build, and flashing.
- Part 11: the data files (keyframes, gaits, generated headers), the CMA-ES searches that produced them, and the walking score.
- Part 12: closing: the code tour, common changes, what is not covered, where to go next, reproducibility, and git. The glossary is Appendix A.

The viewer for the walking robot and the GIF tool are documented separately in [`view_walk.md`](view_walk.md). Part 0 explains how to run them.

The numbers and file names below were checked against the code in this repository and against saved results where a result exists. Line numbers refer to the files as they are now. Where a claim could not be checked, the text says so.

</details>

![Figure 0.1: the whole pipeline. Training runs on a PC in simulation; the robot runs only the exported C network, fed by its own IMU and servo read-back.](imgs/rl_overview.png)

*Figure 0.1: the whole pipeline. Training runs on a PC in simulation; the robot runs only the exported C network, fed by its own IMU and servo read-back.*

<details open>
<summary> <b>Part 0: Start here (the robot, the words, and the setup)</b></summary>

This part is for a reader who has never seen TARS. It explains the robot, the words used in the rest of the document, the tools you need, and how to check that your machine works. Nothing here trains a network. Parts 1 to 10 assume this part is understood.

### 0.1 What TARS is

TARS is a small robot with three servo motors (servos). A servo is a motor with a built-in position controller: you send it a target angle and it moves there. The simulator describes the robot in `tars_rl/model/tars.xml`. The robot body is called `torso`, and the IMU (the accelerometer and gyroscope that sense tilt) sits there on the real robot.

Three joints can move, and each one is driven by one servo:

| Joint in the model | Type | Range in the model | What it does |
|---|---|---|---|
| `lift` | slide (straight line) | -0.016 to +0.016 m (about 16 mm each way) | raises and lowers the slider that carries both legs |
| `hip_l` | hinge (rotation) | -2.6 to +2.6 rad | swings the left leg |
| `hip_r` | hinge (rotation) | -2.6 to +2.6 rad | swings the right leg |

The get-up policy outputs three numbers, one per joint. Part 3 explains how those numbers become servo targets.

![Figure 0.2: the TARS joint tree](imgs/rl_p0_joints.png)

*Figure 0.2: the TARS joint tree from the MuJoCo model. Each arrow is a child body attached to its parent. The `slider` body carries both hips, so `lift` moves both legs together.*

### 0.2 What the project does

The same robot has two behaviours that the project develops:

- **Walking.** A forward gait (a repeating pattern of leg motions) was found by a search method called CMA-ES, a black-box optimiser that tries many parameter sets and keeps the best. The firmware holds the result as the v9 gait. This document does not cover walking. [`view_walk.md`](view_walk.md) covers the walk viewer.
- **Getting up.** If TARS falls on its back or its front, it must stand up again. The firmware has a fixed sequence of poses (keyframes) found the same way. The learned policy is an alternative. The firmware's supervisor chooses between them for each attempt (Part 10, sections 10.9 and 10.10). This document is about the learned get-up policy.

### 0.3 Words you will meet

The rest of the document uses these words in their RL meanings. Appendix A has the full glossary.

| Word | Plain meaning |
|---|---|
| observation | the numbers the policy is given (28 numbers, Part 2) |
| action | the numbers the policy outputs (3 numbers, Part 3) |
| policy | the function from observation to action; here, a neural network |
| reward | one number per step that says how good the last step was (Part 4) |
| episode | one attempt, from a start pose until success or time-out |
| environment | the thing the policy acts in; here, the MuJoCo simulator |
| return | the sum of rewards over an episode, with later rewards counting a little less (Part 4, section 4.10) |
| checkpoint | a saved file (`.pt`) containing the network weights and settings |
| firmware | the program that runs on the robot's chip |

### 0.4 What you need to know first

You do not need a machine-learning course. You need the following:

- **Running a Python script** from a terminal, and reading the last lines of an error message (the traceback).
- **Activating a virtual environment.** A virtual environment is a folder of Python packages kept separate from the rest of the machine. The commands are in section 0.7.
- **Arrays.** A list of numbers with a shape. The policy takes an array of 28 numbers and returns an array of 3. A PyTorch *tensor* is the same idea, able to run on a GPU and to remember how it was computed.
- **A layer.** One layer multiplies its input by a matrix, adds a vector (the bias), and applies a function such as `tanh`, which squashes each value into the range -1 to +1.
- **A `.pt` file** is a PyTorch checkpoint: a saved dictionary, here with the weights and the settings used to train them.
- **C.** The firmware is written in C. You need to read a function's inputs and outputs. You do not need to write C to follow this document.
- **Derivative as slope.** Part 5 explains the learning step in words; the only calculus used is "the slope tells you which way to move".

### 0.5 MuJoCo in five minutes

MuJoCo is a physics engine. It takes a model, a description of bodies, joints, and motors in an XML file (the MJCF format), and advances the model through time in small steps. In this project one physics step is 2 ms, and the simulator groups these steps into 20 ms base steps and 100 ms decisions (Part 1, section 1.4).

Each step the engine does the following:

1. reads the motor commands;
2. computes the forces from the motors, gravity, friction, and contacts with the floor;
3. moves every body a little.

The code also simulates the sensors. For example, the simulated IMU reads the torso's acceleration and rotation rate, and adds noise and delay (Part 2, section 2.6). The model file is `tars_rl/model/tars.xml`. Two ways to see it:

```bash
python -m mujoco.viewer --mjcf=model/tars.xml     # interactive window, run from tars_rl/
```

and the walk viewer and GIF tool, described in [`view_walk.md`](view_walk.md).

### 0.6 The project map

![Figure 0.3: the project folders](imgs/rl_p0_project_map.png)

*Figure 0.3: the project folders and what each one is for. The firmware is the first row. Everything else runs on a PC.*

| Folder | What you will find there |
|---|---|
| `main/boards/tars/` (repository root) | the firmware for the TARS board: tasks, controller, network runtime, generated weights |
| `tars_rl/model/` | the MuJoCo robot model (`tars.xml`) and its meshes |
| `tars_rl/sim/` | the simulator and the environments: `tars_env.py`, `getup_env.py`, `vec_env.py` |
| `tars_rl/rl/` | training, evaluation, and export scripts |
| `tars_rl/calib/` | the servo fit (`servo_fit_v1.json`) and the calibration evaluation |
| `tars_rl/data/` | keyframes and gait parameters used by the simulator |
| `tars_rl/checkpoints/` | trained networks shipped with the repository |
| `tars_rl/runs/` | your own outputs from training and evaluation (git-ignored) |
| `tars_rl/doc/` | this document, the viewer document, and the figures |

### 0.7 Setup (once per machine)

The commands below are the ones in `tars_rl/README.md`. Run them from the `tars_rl/` folder. The README asks for Python 3.11 and a C compiler (`cc`). Video output also needs FFmpeg.

```bash
cd tars_rl
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The pinned packages are `mujoco==3.17.0`, `numpy==2.4.6`, `torch==2.14.1`, `cma==4.5.0`, and `Pillow==13.0.0`. Check the install:

```bash
python -c "import mujoco, torch; print(mujoco.__version__, torch.__version__)"
```

The output should show `3.17.0` and `2.14.1`. If a package is missing, the error names it; install it with the same `pip` command.

Two notes. The first run of any script that uses the C controller compiles a shared library into `tars_rl/.build/`, so it needs `cc`. The repository also has a `uv` setup (`uv run python ...`); either works, but do not mix them in one folder.

### 0.8 First look: three checks that need no training

**1. Open the robot.** The viewer command in section 0.5 opens TARS. Use the mouse to change the view (the viewer's own controls; they are not documented in this repository). Close the window to stop.

**2. Walk the robot.** The walk viewer runs the firmware's C controller on the simulated robot:

```bash
python rl/view_walk.py
python rl/view_walk.py --gif doc/imgs/view_walk.gif --T 10
```

See [`view_walk.md`](view_walk.md) for every option.

**3. Run the get-up controller in simulation.** This is the test that Part 8 uses as gate G3. It starts TARS on its back and on its front, lets the firmware's supervisor try to get up, and counts the successes. The command below uses the network only (mode 2):

```bash
python rl/test_c_loop.py getup data/getup_cma/back_tau1.0_rate8.0.npy --n 12 --getup_mode 2
```

On the machine used for this document, the output was:

```
getup_mode = 2
C-in-loop GETUP from back : success 12/12  mean time 2.8s (incl. wait + retries up to 3)
C-in-loop GETUP from front: success 12/12  mean time 2.9s (incl. wait + retries up to 3)
```

Your numbers may differ slightly. Read them as follows: 12 out of 12 means the robot stood up in every trial; the mean time is how long it took, including waiting and retries. The `--getup_mode` flag selects who gets up: 0 for keyframes only, 1 for the network on the first and third attempts, 2 for the network only (Part 8, section 8.6 has the full comparison).

### 0.9 Python versions on this machine

The setup commands in Section 0.7 use Python 3.11, because `tars_rl/README.md` asks for it (line 7 and line 10 create the environment with `python3.11`). The project folder on this machine already has a `.venv`, and its interpreter is Python 3.14.11 (`tars_rl/.venv/bin/python -V`). Two versions are therefore in use, and it is worth checking which one a command runs with.

**The pinned packages.** `tars_rl/requirements.txt` pins `mujoco==3.17.0`, `numpy==2.4.6` and `torch==2.14.1`. A pin fixes the package version, but it does not check that a package is built for your Python version. This document has not tested whether these pins install on Python 3.11 or on Python 3.14.

**How to check.**

```bash
cd tars_rl
python3.11 -V                    # the version the README asks for
.venv/bin/python -V              # the version of the existing .venv
```

If the two differ and you want the README's version, create a new environment with `python3.11 -m venv .venv-311`, install the requirements into it, and use that environment for the commands in this document. Keep the other one; do not delete it without checking that nothing depends on it.

**What a mismatch can do.** A different Python version can change the numbers you see in a short run. It can also stop a package from loading. Either way, record the version in the run's notes (Section 12.7).

Exercise: run the two `-V` commands above. Write down both versions. Which one does `python` (without a path) use in your shell?

### 0.10 Neural networks and probability, in one page

This section gives the two ideas the rest of the document uses without explaining: what a network computes, and what it means for the policy to be a probability distribution. Skip it if both are familiar.

**A network is a function with adjustable numbers.** A network takes an input vector and returns an output vector. Its behaviour is set by its *weights* (the matrix entries) and *biases* (the offsets). Each layer does the same two things: it multiplies its input by a weight matrix and adds a bias, then applies a simple nonlinear function to each value. For the actor:

$$h_1 = \tanh(W_1\,x + b_1), \qquad h_2 = \tanh(W_2\,h_1 + b_2), \qquad a_{\text{mean}} = W_3\,h_2 + b_3$$

Here $x$ is the 28-number observation, and the weights and biases together are the 20 611 numbers of the actor (Part 1, section 1.3). The `tanh` function squashes any number into the range $(-1, 1)$. The nonlinearity matters: without it, the three layers would collapse into one matrix multiplication and could only draw straight-line relationships. Worked number: with $W_1 = 0.5$, $x = 2$ and $b_1 = 0$, the hidden value is $\tanh(1) = 0.762$.

**Training changes the numbers, one small step at a time.** Training needs a score to improve. For the policy that score is the expected return (Part 4, section 4.10). For each weight, training asks how the score would change if that weight moved a little. That slope is the *gradient*. The update moves every weight a small distance in the direction that raises the score:

$$\theta \leftarrow \theta + \eta\,\nabla_\theta J(\theta)$$

Here $\theta$ stands for all the weights, $J$ is the score, $\nabla_\theta J$ is the gradient, and $\eta$ is the *learning rate*, the size of the step. If $\eta$ is too large, the score jumps around; if it is too small, learning is slow. PPO (Part 5) is a particular, carefully limited version of this update.

**The policy is a probability distribution, not one number.** The actor gives a mean $\mu$ for each joint. The action is then drawn from a bell curve (a *Gaussian* or *normal* distribution) centred on that mean, with a standard deviation $\sigma$ that sets how far draws typically land from the mean. About two thirds of the draws fall within one $\sigma$ of $\mu$, and about 95 % within $2\sigma$. Three words are used in Part 5:

- The **probability** of an action is high where the curve is high. For a continuous action, the curve gives a *density*, and only ratios of densities matter here.
- The **log-probability** is the logarithm of that density. It is used because it turns products into sums and stays a usable number when the density is tiny.
- The **probability ratio** $r = \pi_{\text{new}}(a)/\pi_{\text{old}}(a)$ compares the new policy with the old one for the same action. It is computed as $\exp(\log\pi_{\text{new}} - \log\pi_{\text{old}})$. A ratio of 1.2 means the new policy makes that action 20 % more likely than the old one did.

Worked number: with $\mu = 0$ and $\sigma = 0.02$, an action of $0.02$ is one standard deviation from the mean. The network's job is to move $\mu$ toward good actions and to shrink $\sigma$ when the policy is reliable (Part 3, section 3.5).

**Exercise.** With $W_1 = -0.5$, $x = 2$ and $b_1 = 0.5$, compute the hidden value $\tanh(W_1 x + b_1)$. Then say in one sentence what happens to the hidden value if the weight is increased to $0$.

### 0.11 Checkpoint for Part 0

1. Which three joints does the policy drive, and which of them is a slide rather than a hinge?
2. What is the difference between an observation and an action, and how many numbers is each?
3. What is an episode, and what does the return add up?
4. What does a `.pt` file contain?
5. Which command tells you that PyTorch and MuJoCo are installed at the pinned versions?
6. In test 3, what does "mode 2" mean, and what would a result of 0/12 tell you?
7. What are the two Python versions in this document, and which one would a bare `python` command use on your machine?

</details>

<details open>
<summary> <b>Part 1: The existing pipeline</b></summary>

### 1.1 Problem in one paragraph

The robot starts on its back or front, or in a random pose, and must stand up. A policy (a neural network) chooses servo targets every 0.1 s. The simulator returns the next observation and a reward. PPO (Proximal Policy Optimization) adjusts the network weights so that episodes with higher reward become more likely. The trained network is then exported to C and run on the robot's ESP32-S3.

![Figure 1.1: the agent-environment loop. The policy acts, the environment returns the next observation and reward, and the critic is used only during training.](imgs/rl_p1_loop.png)

*Figure 1.1: the agent-environment loop. The policy acts, the environment returns the next observation and reward, and the critic is used only during training.*

![Figure 1.2: the three start poses the get-up policy is trained from. Left to right: back, front, random (seed 6003, no randomisation). The policy sees only the 28-number observation, not these images.](imgs/rl_p1_starts_sim.png)

*Figure 1.2: the three start poses the get-up policy is trained from. Left to right: back, front, random (seed 6003, no randomisation). The policy sees only the 28-number observation, not these images.*


### 1.2 The files that matter

| File | Role | Key lines |
|---|---|---|
| `sim/tars_env.py` | Physics simulator wrapper: sensors, actuators, base reward, dimensions | `OBS_FRAME` 26, `OBS_DIM` 27, `ACT_DIM` 28, `PRIV_DIM` 29, `_frame()` 398, `_obs()` 405, `_priv()` 575 |
| `sim/getup_env.py` | Get-up task on top of `TarsEnv`: action repeat, speed limits, time input, rewards | `GETUP_DEFAULTS` 22, `step()` 86 |
| `sim/vec_env.py` | Runs many environments in parallel worker processes | `_worker()`, `VecTars` |
| `rl/ppo.py` | Network (`ActorCritic`), input normalisation (`RunningNorm`) | `RunningNorm` 24, `ActorCritic` 55 |
| `rl/ppo_getup.py` | Training loop and command-line arguments | `train()` 34, arguments 184–215 |
| `rl/eval_getup.py` | Evaluates a checkpoint on fixed seeds | `main()` 80 |
| `rl/export_getup_c.py` | Converts a checkpoint to a C header for the firmware | — |
| `checkpoints/getup_ppo_c3/final_it500.pt` | The trained get-up policy used as the example | — |

Line numbers come from the current files; they will move if the code changes. Search for the names if they don't match.

### 1.3 Dimensions

These come from `sim/tars_env.py`:

```python
OBS_FRAME = 12                         # one frame: gravity (3), gyro (3), joint targets (3), previous action (3)
OBS_DIM   = 2 + 2 + 2 * OBS_FRAME      # = 28: command (2), clock (2), current frame (12), previous frame (12)
ACT_DIM   = 3                          # left hip, right hip, lift
PRIV_DIM  = 18                         # privileged simulator state, seen only by the critic
```

The checkpoint confirms these sizes. The weights are stored under the key `net` (Section 1.9). Its tensor shapes are:

| Tensor | Shape | Meaning |
|---|---|---|
| `actor.0.weight` | 128 × 28 | actor input is the 28-number observation |
| `actor.4.weight` | 3 × 128 | actor output is 3 numbers (the action mean) |
| `critic.0.weight` | 256 × 46 | critic input is observation (28) + privileged state (18) |
| `critic.4.weight` | 1 × 256 | critic output is one number (the value) |
| `log_std` | 3 | learned log standard deviation per action dimension |

![Figure 1.3: the two networks. The actor (blue) has 20 611 parameters and is the only part on the robot. The critic (orange) has 78 081 parameters and is used only in training, to estimate values.](imgs/rl_networks.png)

*Figure 1.3: the two networks. The actor (blue) has 20 611 parameters and is the only part on the robot. The critic (orange) has 78 081 parameters and is used only in training, to estimate values.*

The PyTorch module tree of the actor, printed by `print(net.actor)` on the loaded checkpoint:

```text
Sequential(
  (0): Linear(in_features=28, out_features=128, bias=True)
  (1): Tanh()
  (2): Linear(in_features=128, out_features=128, bias=True)
  (3): Tanh()
  (4): Linear(in_features=128, out_features=3, bias=True)
)

log_std: [-3.918060541152954, -4.089893817901611, -3.260560989379883]
```

The same network as a traced operator graph (`torch.fx`, the PyTorch tracer), drawn from the loaded modules. The critic receives the 46-value input because `ActorCritic.value()` concatenates the observation and the privileged state before the network.

![Actor operator graph](imgs/rl_p1_fx_actor.png)

*Figure 1.4: the actor as a PyTorch operator graph. Three linear layers and two tanh activations. The Gaussian sampling that turns the 3 means into actions is not part of this network; it is applied in the training code (Part 3, section 3.5).*

![Critic operator graph](imgs/rl_p1_fx_critic.png)

*Figure 1.5: the critic as a PyTorch operator graph. Its input is 46 values (28 observation plus 18 privileged). Used only in training.*

![Figure 1.6: parameters per tensor in the final checkpoint. The actor (blue) has 20 611 numbers and is the only part the robot uses. The critic (orange) is larger, but is used only during training.](imgs/rl_p1_params.png)

*Figure 1.6: parameters per tensor in the final checkpoint. The actor (blue) has 20 611 numbers and is the only part the robot uses. The critic (orange) is larger, but is used only during training.*

### 1.4 Time scales

| Quantity | Value | Where it comes from |
|---|---|---|
| Physics step | 2 ms | `DT_PHYS` in `tars_env.py` |
| Base control step | 20 ms | `DT = DT_PHYS * DECIM` in `tars_env.py` |
| Policy decision | 100 ms | `action_repeat = 5` base steps, in `GETUP_DEFAULTS` |
| Episode length | 12 s = 600 base steps | `max_steps = 600`, in `GETUP_DEFAULTS` |
| Decisions per episode | 120 | 600 ÷ 5 |

So the policy decides 10 times per second, and an episode has 120 decisions.

![Figure 1.7: time scales](imgs/rl_p1_timing.png)

*Figure 1.7: the time scales. The 2 ms physics steps group into 20 ms base steps, 5 base steps make one 100 ms decision, and 120 decisions make the 12 s episode.*

### 1.5 What one step looks like

1. The environment holds the current state and produces a 28-number observation `obs` and an 18-number privileged vector `priv`.
2. The policy receives `obs` and outputs a Gaussian distribution over the 3 actions. Sampling it gives an action `a` in [-1, 1]³.
3. `GetupEnv.step(a)` clips `a` to the servo speed limits and applies it for 5 base steps (100 ms). During those steps the physics runs and the IMU is read.
4. The environment returns the new `obs`, a scalar reward, and a `done` flag that marks the end of the episode.

The action is held constant for 5 physics control steps. This makes exploration coherent over 100 ms rather than jumping every 20 ms.

### 1.6 Observation contents (preview of Part 2)

`_obs()` builds the observation from its parts:

```python
cmd_n  = [cmd[0] / 0.08, cmd[1] / 0.8]               # command, normalised
clock  = [sin(2π·phase)·moving, cos(2π·phase)·moving] # gait phase, zero when not walking
frame  = _frame()                                     # 12 numbers, see below
obs    = concat([cmd_n, clock, frame, prev_frame])    # 28 numbers
```

For the get-up task, `GetupEnv._obs()` replaces the first entry with elapsed time: `obs[0] = min(t / 10, 1.5)`. The command slot is unused. Part 2 explains each sensor term.

### 1.7 Parallel environments (`VecTars`)

Training does not run one environment. It runs many, in parallel worker processes:

```python
vec = VecTars(n_workers=8, envs_per_worker=32, env_kwargs, seed, env_cls=GetupEnv)
# 8 × 32 = 256 environments
obs, priv, rew, done, trunc, fobs, fpriv, stats = vec.step(actions)   # actions shape (256, 3)
```

Key points:

- **Processes, not threads:** `mp.get_context('spawn')` (`sim/vec_env.py:62`) starts each worker as a fresh interpreter, so workers do not inherit the parent's PyTorch or MuJoCo state. Each worker runs its own simulator, so the simulations run truly in parallel.
- **Several environments per worker:** each worker steps 32 environments in a loop. This reduces the number of messages between processes.
- **Final observations:** when an episode is truncated, `fobs` holds the last observation before the reset. PPO uses it to bootstrap the value of the cut-off episode.
- **Statistics:** `stats` records, for each finished episode, its return, length, whether it succeeded, the start pose (`kind`), and the plant (`orig` or `cal`).

![Figure 1.8: VecTars](imgs/rl_p1_vecenv.png)

*Figure 1.8: VecTars. The main process holds the policy; each worker process runs its own simulator copies. Actions go down and results come back up once per step.*

### 1.8 One training iteration

`train()` in `rl/ppo_getup.py` repeats these steps every iteration:

1. **Collect** `T = horizon` = 48 decisions from all 256 environments. That is 256 × 48 = 12 288 transitions per iteration.
2. **Compute values and advantages** with generalised advantage estimation (GAE).
3. **Update** the network for `epochs = 5` passes over the data, in `minibatches = 8` chunks, using the clipped PPO loss.
4. **Log** one row to `log.csv` and print a summary every `print_every` iterations.
5. **Save** `last.pt` every `save_every = 20` iterations, and `best.pt` when the success rate is at its best.

![Figure 1.9: one training iteration](imgs/rl_p1_iteration.png)

*Figure 1.9: one training iteration. The loop repeats until `--iters` is reached.*

`train()` begins at line 34 of `rl/ppo_getup.py`. The loop follows the setup code that builds the environment, the network, and the optimiser.

### 1.9 Checkpoint contents

Each checkpoint is a Python dictionary saved with `torch.save`. It has five keys:

| Key | Contents |
|---|---|
| `net` | the network weights (`ActorCritic.state_dict()`) |
| `onorm` | running mean, variance, and count of the observation normaliser |
| `pnorm` | running mean, variance, and count of the privileged-state normaliser |
| `args` | every command-line argument used for the run |
| `it` | the iteration at which it was saved |

Keeping `args` in the file is important. It records how the policy was trained, so the run can be reproduced later.

### 1.10 Configuration: defaults versus the final run

The defaults in `GETUP_DEFAULTS` are not the same as the settings used for `final_it500.pt`. The README in `tars_rl/README.md` gives the command for that run, with these `env_kw` overrides:

```json
{"reward_mode": "v2", "continue_after_success": false, "act_pen": 0.3,
 "obs_q_mode": "cmd", "imu_clip": true, "vel_cap": 7.5, "vel_pen": 0.03, "p_weak": 0.25}
```

Always reproduce a result with the exact settings stored in its `args`. Use:

> **Security note:** `torch.load(..., weights_only=False)` can run arbitrary code when loading a file. Load only checkpoints you created or trust. The repo's scripts use `weights_only=False` because the checkpoint stores NumPy arrays and a dictionary of settings. Keep that in mind when you share checkpoints.

```python
import torch
ck = torch.load("checkpoints/getup_ppo_c3/final_it500.pt", weights_only=False)
print(ck["args"])           # the full training configuration
```

Use the file's `args` as the source of truth, not the defaults in the code.

### 1.11 Exercise: run the existing policy once

These steps use only existing commands. They confirm the setup works, and they let you read the logs before training anything new.

```bash
cd tars_rl
uv run python rl/eval_getup.py --policy checkpoints/getup_ppo_c3/final_it500.pt \
    --no-keyframes --plants cal --kinds back,front --n 4 --procs 2
```

What to look for in the output:

- the success count for each start pose (`back`, `front`)
- the time to success (`tsucc`)

Then run a 5-iteration smoke test of the training loop, to confirm `log.csv` is written:

```bash
uv run python rl/ppo_getup.py --iters 5 --workers 2 --envs_per_worker 4 --out runs/smoke
cat runs/smoke/log.csv
```

The second command writes one row per iteration with the columns described in Part 6.

### 1.12 Checkpoint for Part 1

Before moving on, you should be able to answer these questions from memory:

1. What are the 28 observation numbers, and which part is the critic's extra input?
2. How many simulation steps are in one policy decision, and how many decisions are in one episode?
3. Why does `VecTars` use processes instead of threads?
4. Which key of the checkpoint records the training configuration?
5. Why must the defaults in the code not be trusted as the configuration of `final_it500.pt`?

</details>

<details open>
<summary> <b>Part 2: The observation vector</b></summary>

### 2.1 Why the observation matters

The actor (the policy network) sees only the 28 numbers in the observation. Everything it knows about the robot must fit there. Two rules follow:

1. **Only use what the firmware can measure.** The policy must run on the ESP32-S3, which has an IMU, servo read-back, a clock, and the previous action it sent. It cannot see the simulator's true body velocity or the ground contact.
2. **Keep the layout fixed.** The network learned the meaning of each slot. Changing the order or scale of a slot after training makes the checkpoint useless, and the firmware must build the same vector in the same order.

![Figure 2.1: TARS joints and sensors. Schematic, not to scale. Joint names are from model/tars.xml. The IMU sits in the torso, and the observation stores the negated body-up vector.](imgs/rl_robot_schematic.png)

*Figure 2.1: TARS joints and sensors. Schematic, not to scale. Joint names are from model/tars.xml. The IMU sits in the torso, and the observation stores the negated body-up vector.*

![Actor input layout](imgs/rl_p2_obs_layout.png)

*Figure 2.2: the 28 slots of the actor input. Slot 0 is the elapsed time in the get-up task. Slot 1 is the command, which the get-up task does not use. The current frame (slots 4–15) and the previous frame (slots 16–27) have the same 12-value layout.*

### 2.2 Slot by slot

| Slots | Name | Formula (from the code) | Source on the robot |
|---|---|---|---|
| 0 | time (get-up only) | `min(t / 10, 1.5)` | firmware clock, `t` in seconds |
| 1 | command, second part | `cmd[1] / 0.8` (unused in get-up, so 0) | — |
| 2–3 | gait clock | `sin(2π·phase)·moving`, `cos(2π·phase)·moving` | gait phase, zero when standing |
| 4–6 | body-up vector, negated | `-up` (3 numbers) | IMU attitude filter |
| 7–9 | gyro, scaled | `gyro × 0.25` (3 numbers) | IMU gyro |
| 10–11 | hip positions, normalised | `q_hip / 2.4` (2 numbers) | servo read-back or previous command |
| 12 | lift position, normalised | `q_lift / 0.014` | servo read-back or previous command |
| 13–15 | previous action | `a_prev` (3 numbers) | the action applied one base step earlier (20 ms). The firmware copies the current hip and lift positions here instead (Section 10.12) |
| 16–27 | previous frame | the whole 12-number frame from one base step earlier (20 ms, not the previous 100 ms decision) | stored by the firmware |

The frame is built by `_frame()` in `sim/tars_env.py` (line 398). It returns 12 numbers in this order: `[-up, gyro × 0.25, hip / 2.4, lift / 0.014, a_prev]`. `_obs()` (line 405) stacks the command, the clock, the current frame, and the previous frame.

### 2.3 Why the attitude is stored as `-up`

`up_body()` returns the world's up direction expressed in the robot's body frame. When the robot stands upright, this vector is `(0, 0, 1)`. The observation stores its negative, so an upright robot gives `(0, 0, -1)`.

The sign is a convention, not a physical requirement. What matters is that the firmware builds the same vector. The figure below flips the sign back so that "upright" reads as +1.

### 2.4 What a real trace looks like

The figure shows one episode of the trained get-up policy, starting from a back pose. It is recorded from the same observation the actor receives. The true value is the simulator's own attitude, which the actor never sees.

![Signals over one episode](imgs/rl_p2_signals.png)

*Figure 2.3: top, the body-up vector (the actor sees the negated values; the dashed line is the true simulator value, which the actor does not see). Middle, the gyro in rad/s. Bottom, the time input and the normalised servo read-back.*

The rendered frames show the same episode at decisions 0, 9, 18, and 26 (0 s, 0.9 s, 1.8 s, 2.6 s). The robot starts on its back and ends standing.

![Rendered frames of the episode](imgs/rl_p2_frames.png)

*Figure 2.4: four simulator renders from the episode, left to right, showing the robot's pose over time. They are not the robot's camera: the actor never receives images. The policy sees only the 28 numbers in Figure 2.2.*

![Figure 2.5: the 28 slots over one recorded episode. Each row is one slot; the colour is its value. Time-varying slots change; the clock and the previous-action slots show the motion.](imgs/rl_p2_heatmap.png)

*Figure 2.5: the 28 slots over one recorded episode. Each row is one slot; the colour is its value. Time-varying slots change; the clock and the previous-action slots show the motion.*

![Figure 2.6: the range each slot group covers during the episode. Values outside the dotted lines (+/-1) are possible but rare here.](imgs/rl_p2_ranges.png)

*Figure 2.6: the range each slot group covers during the episode. Values outside the dotted lines (+/-1) are possible but rare here.*

Three things to notice:

- **The IMU lags the truth slightly.** The estimated up vector (the green line) follows the true value (dashed) with a small delay and a little smoothing. The filter is a Mahony complementary filter (`sim/tars_env.py`, line 43). It fuses gyro and accelerometer, so it lags during fast motion. Part 4 covers the reward that depends on this.
- **The gyro spikes early and settles to zero** once the robot is still. This is the signal that tells the policy the motion has damped out.
- **Time is a slow ramp.** It is the only slot that changes at a constant rate. Its job is to let a feed-forward network sequence the get-up stages.

### 2.5 Normalising the inputs, and what the actor is given for the joints

**Equation 2.1: the observation normaliser.** Before the network sees an observation, each number is centred and scaled by running statistics, then clipped (`rl/ppo.py` line 40):

$$\tilde{x}_i = \operatorname{clip}\!\left(\frac{x_i - \mu_i}{\sqrt{\sigma_i^2 + 10^{-8}}},\; -10,\; 10\right)$$

Here $\mu_i$ and $\sigma_i^2$ are the running mean and variance of input $i$ (stored in the checkpoint under `onorm`). The clip stops one unusual reading from dominating. Worked number: with $\mu = 1$ and $\sigma^2 = 4$, an input of $x = 2$ becomes $(2-1)/\sqrt{4} = 0.5$.

The servos report their position as integer counts. One count is `300°/1024 ≈ 0.293°` (`COUNT_RAD` in `tars_env.py`). The simulator reproduces this quantisation, with noise, when it reads the joints.

The get-up run used `obs_q_mode = 'cmd'`. The observation then contains the previously commanded target, not a servo read-back. This matters for the firmware:

| `obs_q_mode` | What slots 10–12 contain | Needs servo read-back? |
|---|---|---|
| `meas` | measured position, with quantisation and noise | yes |
| `cmd` | the target sent last time, after the dead-band | no |

The checkpoint `final_it500.pt` was trained with `cmd`, so the firmware must use the same mode. Using read-back on the robot when the policy was trained on commands would shift every input.

### 2.6 Sensor realism: what the training adds

The simulator adds the sensor faults the real robot has, so the policy does not overfit clean signals:

| Effect | Setting | Typical value in code |
|---|---|---|
| Accelerometer noise | `acc_noise` | 0.12 (only when `randomize` is on) |
| Gyro noise | `gyro_noise` | 0.015 |
| Servo read-back quantisation | `COUNT_RAD` | 0.293° per count |
| IMU lag, in 10 ms samples | `imu_lag_samples`, `imu_lag_jitter` | 0 and 0 by default; the calibrated plant sets 1 and ±1 (Part 7, section 7.11) |
| IMU saturation (real QMI8658 limits) | `imu_clip` | ±2 g and ±1000 dps when on |

The last row matters for the real sensor. A fast get-up can exceed the IMU's range, and the policy should never see values the sensor cannot report. That is why the final run used `imu_clip: true`.

### 2.7 Which parts run on the firmware

| Slot group | Firmware source | Status |
|---|---|---|
| 0 time | ESP32 clock | straightforward |
| 2–3 gait clock | gait phase counter | needed only for walking |
| 4–9 attitude and gyro | Mahony filter `tars_mahony_*` in `main/boards/tars/tars_rl_core.h`; the simulator's `Mahony` class (`sim/tars_env.py`, line 43) is its model | check the gain `kp` and the units match before deploying |
| 10–12 joints | servo read-back or stored targets | depends on `obs_q_mode` |
| 13–15 previous action | stored last output | trivial |
| 16–27 previous frame | stored last frame | trivial |

Check the IMU row carefully. The simulator's filter and the firmware's filter must agree on units, sign, and update rate. A mismatch here is the most common reason a simulated policy fails on hardware.

### 2.8 Attitude: how the robot knows which way is up

The policy's most important input is the *up vector*: the direction of the robot's body-up axis, expressed in body coordinates. When TARS lies on its back, the up vector points toward the floor. When it stands, it points at the sky.

The real robot has no direct sensor for this. It estimates the up vector from the IMU:

- The **accelerometer** measures gravity when the robot is not accelerating, so it points along the body's down direction. But when the robot moves or shakes, the accelerometer also measures that motion, so it is noisy.
- The **gyroscope** measures how fast the body rotates. Integrating it tracks the orientation well over a short time, but small errors add up and drift.

A complementary filter combines the two: it trusts the gyroscope over short times and the accelerometer over long times. The firmware uses a Mahony filter, implemented in `main/boards/tars/tars_rl_core.h`. Its functions are:

| Function (in `tars_rl_core.h`) | What it does |
|---|---|
| `tars_mahony_init` | sets the filter gain `kp` |
| `tars_mahony_init_from_acc` | starts the estimate from one accelerometer reading |
| `tars_mahony_update` | one filter step from the gyroscope and accelerometer readings and the time step `dt` |
| `tars_mahony_up_body` | returns the estimated up vector in body coordinates |

In training, the simulator does not run this filter. It gives the policy the true up vector from MuJoCo, after adding the sensor effects of Part 2, section 2.6, such as noise and delay. The option `imu_clip` (on in the final run) clips the simulated IMU to the real chip's range: the accelerometer to ±19.62 m/s² (±2 g) and the gyroscope to ±17.45 rad/s (±1000 °/s), as in `sim/getup_env.py` lines 73–75. The consequence matters: if the firmware's filter is much worse than the simulated sensor, the policy sees a different world on the robot. Part 8 checks the firmware against the Python code, but a filter comparison on the robot is still needed (Part 8, gate G4).

Exercise: name one case where the accelerometer alone would give a wrong up vector while the robot is still on the floor. (Hint: what else moves the accelerometer?)

### 2.9 Exercise: read one observation by hand

Record a short trace from the get-up environment, with the arms held still, and read the slots. Run it from `tars_rl/` with the project's environment (`.venv/bin/python`, Section 0.9):

```python
import numpy as np
from sim.getup_env import GetupEnv

env = GetupEnv(seed=0)
res = env.reset()                        # reset returns (obs, privileged info)
obs = [res[0]]                           # decision 0 is the reset
for _ in range(11):                      # eleven more decisions, 0.1 s apart
    o, r, done, info = env.step(np.zeros(3))
    obs.append(o)
obs = np.array(obs)                      # shape (12, 28)
print("time slot at decision 10:", obs[10, 0])   # 1.0 s / 10 = 0.1
print("up z at decision 0:      ", -obs[0, 6])   # depends on the start pose of this seed
print("gyro z at decision 1:    ", obs[1, 9] / 0.25)   # undo the 0.25 scale
```

The time slot must read 0.1. The other two values depend on the pose the simulator starts in, so compare them with the posture you see in the viewer (`rl/view_walk.py`), not with a fixed number. If the time slot is not 0.1, re-read section 2.2 before going on.

### 2.10 Checkpoint for Part 2

1. Which slot holds the get-up time, and what is its scale?
2. Why is the attitude stored as `-up`, and what value does an upright robot give?
3. What is the difference between `obs_q_mode = 'meas'` and `'cmd'`? Which one does the final checkpoint use?
4. Which sensor limits does `imu_clip` enforce, and why does that matter?
5. Name two observation slots the firmware must compute itself, and one it can read directly.

</details>

<details open>
<summary> <b>Part 3: The action vector and the servo model</b></summary>

### 3.1 What the policy outputs

The actor outputs three numbers per decision:

| Index | Name | Physical meaning | Scale (get-up task) |
|---|---|---|---|
| 0 | hip L | left hip target angle | action 1.0 = 2.4 rad (137.5°) |
| 1 | hip R | right hip target angle | action 1.0 = 2.4 rad |
| 2 | lift | height of the lift mechanism | action 1.0 = 0.014 m (14 mm) |

**Why the output has no squashing function.** The hidden layers use `tanh`, but the last layer is linear: its output is not passed through any function (`rl/ppo.py`, the `mlp` function at line 43, with `last_gain = 0.01` for the output layer). Two reasons follow from the design:

- The environment clips the action to $[-1, 1]$ (Section 3.6). A `tanh` output would make the mean always lie inside the range, and then the penalty for leaving the range (`act_pen`) could never be triggered.
- A `tanh` output saturates at $\pm 1$, where its slope is almost zero. The gradient would then vanish exactly when the policy wants to push hard, which slows learning.

The small `last_gain` starts the mean close to zero, so the first actions are modest. Training then moves the mean as needed.

Each number is a *normalised* action in `[-1, 1]`. The network never works in radians or metres. The conversion to physical targets is a fixed scale, and the scale is part of the training setup: changing it changes what every action means.

![Action to target mapping](imgs/rl_p3_mapping.png)

*Figure 3.1: a normalised action becomes a physical target by a linear scale. The get-up task uses 2.4 rad for the hips and 14 mm for the lift.*

> **Check in the code:** `TarsEnv` defaults to `hip_scale = 0.6`, but `GETUP_DEFAULTS` in `sim/getup_env.py` overrides it with `HIP = 2.4`. Always read the scale from the environment that trained the policy, not from the base class.

### 3.2 From action to servo command

**Equation 3.1: the policy's distribution.** The policy does not output one action. It outputs a mean and a spread, and the action is sampled from a Gaussian (`rl/ppo.py` lines 56–63):

$$a \sim \mathcal{N}\big(\mu_\theta(s),\; \sigma^2\big), \qquad \sigma = \exp(\texttt{log\_std})$$

$\mu_\theta(s)$ is the actor network's output for the observation $s$, and `log_std` is one learned value per joint (about $-4.1$ to $-3.3$ in the final checkpoint, Section 3.5). At run time the robot uses $\mu_\theta(s)$ directly, with no sampling; the noise only exists during training.

For one decision, the simulator applies this chain (`sim/getup_env.py` `step()` and `sim/tars_env.py` `step()`):

1. **Clip** the raw network output to `[-1, 1]`.
2. **Rate limit** the change per base step (section 3.4).
3. **Scale** to physical targets: `target = action × scale`.
4. **Quantise** to servo counts (section 3.3).
5. **Dead-band**: update the stored target only if the change exceeds a threshold (section 3.3).

Steps 2 to 5 happen inside the simulator and must be reproduced in the firmware. The policy sees only the result of step 1 through its own previous action.

![Figure 3.2: one decision from the network output to the servo command. Each step is a place where the simulator and the firmware must agree (section 3.7).](imgs/rl_p3_decision_flow.png)

*Figure 3.2: one decision from the network output to the servo command. Each step is a place where the simulator and the firmware must agree (section 3.7).*

**Equation 3.2: the servo target in counts** (`sim/tars_env.py` lines 466–472). The command is rounded to whole servo counts, and a new target is sent only when it moves by more than the dead-band:

$$t_q = \operatorname{round}\!\left(\frac{t}{r}\right) r, \qquad \text{send } t_q \text{ only if } |t_q - t_{\text{applied}}| > d\, r$$

Here $r = 300/1024$ degrees (in radians, $0.005114$) for each hip, $r = 0.00013$ m for the lift, and $d$ is the dead-band in counts (0 to 2 in the simulator's randomisation). Worked number: a hip command of $0.3$ rad is $0.3 / 0.005114 = 58.7$ counts, which rounds to 59, so the servo is told $59 \times 0.005114 = 0.3017$ rad.

### 3.3 Servo resolution: counts and the dead-band

A servo does not accept any angle. It accepts integer **counts**. The simulator uses one count = `300° / 1024 ≈ 0.293°` (`COUNT_RAD` in `sim/tars_env.py`).

![Servo resolution](imgs/rl_p3_quant.png)

*Figure 3.3: the servo can be told only whole counts. The staircase is the real command; the grey line is the ideal target.*

The quantisation step is `round(target / COUNT_RAD) × COUNT_RAD`. In normalised action units, one count is about `0.0021` for the hips and `0.0093` for the lift. That is finer than the policy will ever need, so quantisation is a small effect, but the firmware must still round the same way.

The **dead-band** (`db_counts`) is a hysteresis: a new target is applied only if it differs from the current target by more than `db_counts` counts. The default is 0. Under randomisation it is drawn from `0` to `2` counts, to model servo backlash. Command latency (`lat_substeps`, `0` to `8` ms) is randomised in the same way.

### 3.4 The speed limit

The servo has a maximum speed. The get-up environment enforces it on the *action*, once per base step (20 ms), before the simulator moves the joint:

- hips: `rate_hip = 8 rad/s`, which is `8 × 0.02 / 2.4 ≈ 0.067` normalised units per base step
- lift: `rate_lift = 0.25 m/s`, which is `0.25 × 0.02 / 0.014 ≈ 0.357` normalised units per base step

![Speed limit response](imgs/rl_p3_ratelimit.png)

*Figure 3.4: a step command from -1 to +1. The hip needs about 30 base steps (0.6 s) to reach +1. The lift needs about 6 base steps (0.12 s).*

The policy can ask for any value, but the robot moves only as fast as the limit allows. This gives the policy a physical reason to plan slow, smooth motions, and it matches what the firmware's servo speed register can do.

![Figure 3.5: hips commanded to +1 from a back start, one frame per decision. The hip angle rises by 0.40 rad in the first decision and by 0.56 to 0.67 rad in each of the next three, below the 0.8 rad per decision limit from the speed rule in 3.4. It reaches the 2.4 rad clamp at decision 5. Labels show the hip angle read from the simulator.](imgs/rl_p3_hip_sim.png)

*Figure 3.5: hips commanded to +1 from a back start, one frame per decision. The hip angle rises by 0.40 rad in the first decision, then by 0.56 to 0.67 rad per decision, always below the 0.8 rad per decision limit from section 3.4. It reaches the 2.4 rad clamp at decision 5.*

### 3.5 Where the randomness comes from

The actor outputs a **mean** `μ(o)` for each action. During training the environment does not use the mean directly. It draws a sample from the Gaussian of Equation 3.1, which can be written as $a = \mu(o) + \sigma\,\varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 1)$.

`log_std` is a learned parameter, one per action. The sampling makes the policy explore. Without it, the policy would repeat the same motion every time, and PPO could not compare alternatives.

![Sampling](imgs/rl_p3_sampling.png)

*Figure 3.6: left, samples drawn around one mean. Right, the same mean with the noise of the start of training and of the end of training.*

The final checkpoint's values are:

| Stage | `log_std` | σ = exp(log_std) |
|---|---|---|
| initialisation (`--log_std0 -0.6`) | -0.6 | 0.55 |
| final checkpoint, hip L | -3.92 | 0.020 |
| final checkpoint, hip R | -4.09 | 0.017 |
| final checkpoint, lift | -3.26 | 0.038 |

Training reduced the exploration noise by a factor of about 14 to 32 (about 27 and 32 for the hips, 14 for the lift). This is the expected behaviour: once the policy works, exploration is no longer needed, and a small σ gives a more repeatable motion.

On the robot, the firmware uses only the mean `μ(o)`. The random sample is a training device. Check `rl/export_getup_c.py` before deploying to confirm it exports the mean network only.

### 3.6 Clipping and the penalty for leaving the range

A sample can fall outside `[-1, 1]`. The step function clips it, and the clipped value is what the robot executes. The final run used `act_pen = 0.3`, which penalises the excess beyond ±1 (`sim/getup_env.py` `step()`). Without this penalty, a clipped action has zero gradient and the policy can drift to a saturated output without learning from it.

![Policy mean and applied target](imgs/rl_p3_trace.png)

*Figure 3.7: one recorded episode. The policy mean (grey) and the same target after servo quantisation (blue). Rounding moves each target by at most half a count, which is 0.15°, so the two lines lie within 0.15° of each other.*

### 3.7 What the firmware must reproduce

| Step | Simulator | Firmware | Must match |
|---|---|---|---|
| network output | `μ(o)` (mean only) | exported C network | same weights, same input |
| clip | `[-1, 1]` | same | yes |
| rate limit | 8 rad/s, 0.25 m/s, per 20 ms | servo speed setting or a supervisor | yes, or the policy sees different motion |
| scale | 2.4 rad, 14 mm | same constants in `board_config` or the policy header | yes |
| quantise | `COUNT_RAD` | same rounding | yes |
| dead-band | `db_counts` (0 nominal) | same threshold | yes, or the hysteresis differs |

If any row differs, the policy is trained for a robot that does not exist. Part 8 covers how to check this.

### 3.8 How the servo model was fitted

The simulated servo is only an approximation of the real one. The file `tars_rl/calib/servo_fit_v1.json` holds the numbers that make the simulator match the real robot's servo read-back, obtained from a walking test and a first get-up. The fit file lists six parameters:

| Parameter in the file | Used as | Value | What it changes |
|---|---|---|---|
| `kp` | `servo_cal.kp`, a multiplier on the servo's position gain | 0.797 | how strongly the servo pulls toward its target |
| `kd` | `servo_cal.kd`, a multiplier on the servo's velocity gain | 1.183 | how quickly the servo's motion settles |
| `arm` | `servo_cal.arm`, a multiplier on the joint armature (inertia) of the legs (`sim/tars_env.py` line 275) | 1.175 | how hard the legs are to accelerate |
| `tau` | `servo_cal.tau`, a multiplier on the nominal servo model | 0.841 | the servo's torque scale, relative to the datasheet point |
| `fric` | `servo_cal.fric`, a multiplier on the nominal servo model | 0.814 | how much the joint resists motion (the code names it `fric`) |
| `delay_ms` | `cmd_delay_ms`, the delay from command to servo | 15.7 ms | how late the servo starts moving |

The function `calibrated_kwargs` in `calib/eval_cal.py` (line 25) reads these values and builds the settings for the calibrated plant. "Plant" is the word for the simulated robot used as the environment. The calibrated plant adds a random delay of ±4 ms (`delay_jitter_ms`) and a torque range of 1.15 to 1.42 times nominal (`tau_range`).

The file also stores `"cost": 26.72` and `"original_cost": 58.63`. The fit is about 2.2 times better by that number. The file does not say how the cost was defined, and the current code does not compute it, so treat the ratio as the file's own claim. The `walk_rmse` and `getup_rmse` values in the file have no recorded units, so this document does not chart them.

Exercise: the policy is evaluated on the calibrated plant but trained on a mixture of plants (`plant_mix = 0.5` in the final run). Why would a policy trained only on the calibrated plant be more fragile on the real robot?

### 3.9 Exercise: convert one action by hand

Take the policy output `a = 0.5` for the left hip.

1. Target: `0.5 × 2.4 = 1.20 rad`.
2. In degrees: `1.20 × 57.30 ≈ 68.8°`.
3. In counts: `1.20 / 0.005113 ≈ 234.7`, so the servo is told 235 counts, which is `235 × 0.293° ≈ 68.9°`.
4. If the previous action was `-0.5`, the rate limit allows at most `0.067` per base step. So a jump from -0.5 to 0.5 (change 1.0) needs at least 15 base steps (0.3 s).

Check your answer against Figure 3.4, which shows the same ramp.

### 3.10 Checkpoint for Part 3

1. What is the physical meaning of action 1.0 for the lift?
2. Why does the policy's output not go straight to the servo?
3. What is a servo count, and what is the smallest hip change the servo can make?
4. Why is `log_std` learned rather than fixed?
5. Which parts of the action chain must the firmware reproduce exactly, and why?

</details>

<details open>
<summary> <b>Part 4: The reward function</b></summary>

### 4.1 Why the reward decides everything

PPO does not know what "standing up" means. It sees only a number after each step. The reward is the entire specification of the task: whatever raises the total reward is what the policy learns, including behaviour you did not intend. A poor reward produces a policy that scores well and does the wrong thing.

The get-up task uses `reward_mode = 'v2'` in the final checkpoint. This part explains that function term by term, measures it on a real episode, and shows how to check that the policy is doing the task.

### 4.2 Where the reward is computed

The reward is computed once per **base step** (20 ms), inside `TarsEnv.step()`. `GetupEnv.step()` (`sim/getup_env.py`) adds the rewards of the 5 base steps that one decision covers (`action_repeat = 5`), then subtracts the action penalty (`act_pen`) once per decision. So a decision's reward is the sum of 5 base-step rewards minus one action penalty.

The v2 function is `_reward_v2()` in `sim/getup_env.py`, at about line 108.

*Code as it stands at commit f883830 (these files have no uncommitted changes). Lines may move; comments marked `# box:` are added here.*

> **Code box 4.2: the reward in `sim/getup_env.py`** (`_phi` at line 100, `_reward_v2` at line 108; abridged)
>
> ```python
> def _phi(self, up_dot):
>     d = self.d
>     u = max(0.0, min(1.0, up_dot))                     # box: uprightness, clipped to [0, 1]
>     h = min(d.qpos[2] / HIP_H, 1.0)                    # box: height, 1 at standing height
>     n = float(np.exp(-(abs(d.qpos[8]) + abs(d.qpos[9])) / 0.8 - abs(d.qpos[7]) / 0.01))   # box: arms near nominal
>     return 10.0 * u + 5.0 * h + 8.0 * u * u * n        # the potential phi
>
> # inside _reward_v2:
> phi = self._phi(up_dot)
> r = (phi - self._phi_prev) - cfg['time_cost'] - 0.002 * float(w @ w) \
>     - cfg['w_rate'] * float(da @ da) - 0.01 * float(qf @ qf)     # progress, then the penalties
> self._phi_prev = phi
> if self.stand_time > 1.0 and not self.succeeded:     # stable for 1 s: pay the bonus once
>     self.succeeded = True
>     r += cfg['success_bonus']
> ```
>
> **In plain words.** The first term pays for progress: the potential went up since the last decision. The `time_cost`, the gyro, the action-change and the torque terms take a little away each decision. The success bonus is paid once, after one second of stability. Nothing in the code adds a discount to the progress term, which is the caveat in section 4.3.

### 4.3 The potential: progress as a change of state value

The core term is a **potential** `φ(s)` that scores how close the robot is to standing:

```python
u = clip(up_z, 0, 1)                            # 1 when the body is upright
h = min(base_height / HIP_H, 1)                 # 1 when standing at full height
n = exp(-(|hip_L| + |hip_R|)/0.8 - |lift|/0.01) # 1 when the arms are at the nominal pose
phi = 10*u + 5*h + 8*u*u*n                      # maximum 23
```

![The potential function](imgs/rl_p4_potential.png)

*Figure 4.1: the potential as a function of uprightness, for two arm poses. The bonus term `8·u²·n` only pays when the robot is upright and its arms are in the nominal pose. This is why the 8-point term appears only at the end of the stand.*

The per-step progress term is the change in `φ`:

```
progress_t = φ(s_t) − φ(s_{t−1})
```

Summed over an episode, the progress telescopes: the total equals `φ(end) − φ(start)`, whatever path the robot took. That is the key property. A cycle of poses cannot earn reward, because the potential returns to its starting value.

![Telescoping](imgs/rl_p4_telescope.png)

*Figure 4.2: the cumulative progress equals the change in φ at every step (the two lines coincide). Progress depends only on where the robot ends, not on how it moved.*

This form is **potential-based reward shaping**. A known result (Ng, Harada and Russell, 1999) says that adding a term of the form `γφ(s') − φ(s)` does not change which policy is optimal. It changes how fast learning happens, because the policy gets a signal at every step rather than only at success. The reward still favours the same final states.

> **Caveat:** the code's progress term is $\phi(s') - \phi(s)$, with no discount factor. The guarantee above is exact for $\gamma\,\phi(s') - \phi(s)$. With $\gamma = 0.995$ the code's form is an approximation of it. Over one get-up the difference is small (the discount over 27 decisions is 0.87), but it is not zero, and the guarantee should not be quoted as exact for this reward.

### 4.4 All the terms

**Equation 4.1: the get-up reward (`_reward_v2`, `sim/getup_env.py` lines 108–128).** Each decision gives

$$r_t = \underbrace{\phi_t - \phi_{t-1}}_{\text{progress}} - 0.05 - 0.002\,\|\omega\|^2 - 0.02\,\|\Delta a\|^2 - 0.01\,\|\tau/\tau_{\text{nom}}\|^2 - 0.03\sum_j \max(|\dot q_j| - 7.5,\,0)^2 - 0.3\sum_k \max(|a_k| - 1,\,0)^2$$

plus $+30$ once, on the first decision after the robot has stood still for 1 s. The potential is

$$\phi = 10\,u + 5\,h + 8\,u^2 n, \qquad n = \exp\!\left(-\frac{|q_8| + |q_9|}{0.8} - \frac{|q_7|}{0.01}\right)$$

where $u$ is the upright term (the up vector's vertical part, clipped to $[0, 1]$), $h$ is the body height as a fraction of the standing height (capped at 1), and $n$ is near 1 only when the arm joints are close to nominal. The largest possible $\phi$ is $10 + 5 + 8 = 23$.

Where: $\omega$ is the body's angular velocity, $\Delta a$ the change in the policy's action since the last decision, and $\tau$ the servo torques. The $0.05$ is the time cost for one decision (five base steps of $0.01$). The last two sums are penalties that stop the policy from pushing the arms past their known speed and from saturating its actions. Worked number: in the seed-3 episode of Section 4.5, $\phi$ rises from $10.94$ to $21.65$, so the progress sums to about $10.7$; the time cost is $27 \times 0.05 = 1.35$; the total is $37.65$.

These are the per-base-step terms in `_reward_v2()`. The final-run weights are those in `GETUP_DEFAULTS`, unless overridden by the checkpoint's `env_kw`.

| Term | Formula | Weight in the final run | Purpose |
|---|---|---|---|
| progress | `φ(s') − φ(s)` | 1 | move toward a stand |
| time cost | `−time_cost` | 0.01 per base step (0.05 per decision) | finish sooner |
| gyro | `−0.002·‖ω‖²` | 0.002 | damp the body motion |
| action rate | `−w_rate·‖Δa‖²` | 0.02 (default) | smooth commands |
| torque | `−0.01·‖F/τ_nom‖²` | 0.01 | save the servos |
| arm speed | `−vel_pen·Σ max(|q̇| − vel_cap, 0)²` | 0.03 above 7.5 rad/s | keep motions in the verified servo range |
| success | `+30` once | 30 | reward the first stable stand |
| action clip | `−act_pen·Σ max(|a| − 1, 0)²` (per decision) | 0.3 | keep the mean inside ±1 |

The success bonus is paid once, when the robot has been stable for more than 1 s. "Stable" means all of these hold: `up_z > 0.97`, body height `> 0.066 m`, `‖ω‖ < 0.6 rad/s`, and the arms at the nominal pose. The episode continues after success (`continue_after_success = false` means the episode ends at success in this run, so there is no further reward after it).

> **Check the setting:** `continue_after_success` is stored as `false` in the final checkpoint's `args`. The episode therefore ends at the first success, so later decisions earn nothing. The reward-per-decision figure below shows one episode ending at the success bonus.

### 4.5 What the reward did on a real episode

The figure splits each decision's reward into its parts. The values come from the final checkpoint on seed 3, a back start, with the calibrated plant and randomisation off. Replaying this setting reproduces the totals below exactly. The per-decision values are exact decompositions: progress and the success bonus come from the environment's own state, and the time cost is fixed.

![Reward decomposition](imgs/rl_p4_decomp.png)

*Figure 4.3: reward per decision. The blue bars are progress; the success bonus (green) is one bar, at the 27th decision (decision index 26). Time cost and penalties are small (about −0.05 per decision and −1.7 in total) and are hard to see at this scale.*

The totals for this episode:

| Quantity | Value |
|---|---|
| total progress (φ at end − φ at start) | 10.70 |
| time cost (27 decisions × 0.05) | −1.35 |
| penalties (velocity, rate, torque, act_pen) | −1.70 |
| success bonus | +30.00 |
| **total return** | **37.65** |

The success bonus is the largest term, but it is paid only if the robot succeeds. Progress is the largest term that the policy shapes during the episode.

### 4.6 Why speed matters

The time cost is small per step, but it accumulates. A policy that stands up at 2.7 s earns more than one that takes 10 s, even though both end in the same state.

![Return versus time of stand](imgs/rl_p4_speed.png)

*Figure 4.4: the approximate return if the first stable stand happens at time T, using this episode's penalty total. Each extra second costs about 0.5 reward through the time cost.*

### 4.7 Reward hacking: what to watch for

A policy can score well without doing the task. Check these before trusting a run:

1. **Standing still forever.** The time cost is negative, so it can't pay to wait. But a policy that stops moving could still keep progress at zero and avoid penalties. Look for `progress ≈ 0` after the first second.
2. **Jerking for the velocity term.** Rate and velocity penalties are small. The policy might trade them for faster progress. Check the logged arm speeds against `vel_cap`.
3. **Saturating the action.** A mean outside ±1 gets clipped, and clipped actions give no gradient. `act_pen` penalises this. If the mean sits at ±1 for many decisions, increase `act_pen`.
4. **Success on the first stable touch.** The bonus is paid after 1 s of stability, not on the first contact. A policy could balance briefly and then fall. Check that the success time is followed by a stable episode, not a fall.
5. **Weight changes that hide a problem.** If the total return rises but success stops rising, a penalty term may have been weakened. Log each term separately (the figure above is the example).

### 4.8 How to read the reward in a training run

Each iteration of `rl/ppo_getup.py` writes the mean return and success rate to `log.csv`. The return alone does not tell you which term changed. To diagnose a run:

| Symptom in `log.csv` | Likely cause |
|---|---|
| return rises, success flat | the bonus is paid, but the robot does not stay stable; check the stability terms |
| success rises, return flat | the penalties grow to match progress; check `vel_pen` and `act_pen` |
| return rises and `tsucc` falls | the time cost is working; the policy is getting faster |
| return jumps by about 30 once per episode | the bonus is paid; check it is not paid repeatedly |

### 4.9 Where to change the reward (no code is needed to read it)

The reward weights are the keyword arguments of `GetupEnv`, stored in `GETUP_DEFAULTS` and overridden by the `env_kw` JSON recorded in each checkpoint. A new reward is a new `reward_mode` or a new `_reward_*` method in `sim/getup_env.py`. Keep the old mode in place so older checkpoints can still be reproduced.

### 4.10 Return: the number the policy tries to maximise

The reward is one number per decision. The **return** is the sum of all the rewards in an episode, but later rewards count a little less. If the reward at decision $t$ is $r_t$ and the discount factor is $\gamma$, the return from decision $t$ is

$$G_t = r_t + \gamma\, r_{t+1} + \gamma^2\, r_{t+2} + \cdots$$

The discount factor is $\gamma = 0.995$ in the final run (`gamma` in `rl/ppo_getup.py`, one value per decision). Two numbers make this concrete:

- A decision is 100 ms, so the discount is applied 10 times per second.
- The effective horizon, $1/(1-\gamma)$, is 200 decisions, which is 20 seconds. Rewards further away than that count for little.

A back start stands up in about 27 decisions (Part 2, section 2.4). The discount at 27 decisions is $0.995^{27} \approx 0.87$. So the discount barely changes the return within one get-up. It matters more for behaviour that depends on what happens after a long time, which get-up does not have.

Why does the policy maximise the expected return rather than the reward of the next step only? Because a step that costs a little now (for example, moving the arms) can lead to a stand later. The return lets the value of that later stand flow back to the earlier step. Part 5, section 5.9 gives the numbers used by the advantage estimate.

Exercise: an episode gives rewards of 0.5 at each of 27 decisions, then 30 once at decision 27. Compute the return from decision 0, using $\gamma = 0.995$. Then compute it with $\gamma = 0.9$, and explain the difference.

### 4.11 Exercise: compute the cost of waiting

1. Time cost per decision: `0.01 × 5 = 0.05`.
2. Time cost for 120 decisions (the full 12 s): `120 × 0.05 = 6.0`.
3. Using Figure 4.4, a stand at 12 s instead of 2.7 s costs about how much return? Check your answer: `(12 − 2.7) s × 0.5 per s ≈ 4.7`. That is the extra time cost alone; the penalties would change too, but Figure 4.4 holds them fixed.
4. Name one term that would make the policy avoid falling after success, and one that is needed only before success.

### 4.12 Checkpoint for Part 4

1. Why does the potential-based progress term not change which policy is optimal?
2. What are the three conditions for the success bonus, and when is it paid?
3. Which term does the policy use to learn to save the servos?
4. If the total return rises but success does not, what would you check first?
5. Why must the reward weights be recorded with each checkpoint?

</details>

<details open>
<summary> <b>Part 5: PPO, step by step</b></summary>

### 5.1 What PPO is trying to do

PPO (Proximal Policy Optimization, Schulman et al. 2017) improves the policy with gradient steps on data the current policy produced. Its design goal is simple: take the largest improvement the data supports, without changing the policy so much that the estimate of the improvement becomes wrong.

The code in `rl/ppo_getup.py` has three parts per iteration:

1. **Collect** data with the current policy (rollout).
2. **Estimate** how good each action was, using a critic (GAE).
3. **Update** the actor and critic with a clipped objective, for several passes over the same data.

![One PPO update](imgs/rl_p5_update.png)

*Figure 5.1: one update. The 12 288 transitions from one rollout are used for 5 epochs, each split into 8 minibatches, so the optimiser takes 40 steps per iteration.*

### 5.2 The rollout: what is stored

For each of the 48 decisions in the horizon, in each of the 256 environments, `ppo_getup.py` stores:

| Stored | Symbol | Why it is needed |
|---|---|---|
| normalised observation | `o_t` | the actor and critic input |
| normalised privileged state | `p_t` | the critic's extra input |
| sampled action | `a_t` | the action that was taken (before clipping) |
| log-probability of that action | `log π_old(a_t|o_t)` | the denominator of the PPO ratio |
| critic value | `V_old(o_t, p_t)` | the baseline for the advantage |
| reward | `r_t` | the return target |
| done flag | `d_t` | marks the end of an episode |

Two details matter:

- **The action is stored before clipping.** The policy's log-probability refers to the sample it drew. Clipping happens later in the environment, which is why `act_pen` is needed (Part 3).
- **Truncated episodes are bootstrapped.** If an episode is cut off by the time limit rather than ending, the reward gets `γ · V(final observation)` added (`rew[idx] += gamma * fv`). Without this, a time-limit cut would look like a fall.

Observation and privileged-state normalisers update during the first `freeze_norm` fraction of iterations. With the default `--freeze_norm 0.5` and 500 iterations, this stops at iteration 250, so the statistics are fixed for the second half of training.

### 5.3 Generalised advantage estimation (GAE)

The **advantage** `A_t` answers: how much better was the action than what the critic expected from this state? It is computed backwards through the rollout:

```
δ_t   = r_t + γ · V(s_{t+1}) · (1 − d_t) − V(s_t)        # one-step error
A_t   = δ_t + γ · λ · (1 − d_t) · A_{t+1}                 # accumulate with decay λ
ret_t = A_t + V(s_t)                                      # regression target for the critic
```

with `γ = 0.995` (discount) and `λ = 0.95` (GAE smoothing). `λ = 0` gives the one-step error only, which is low variance but biased. `λ = 1` gives the full Monte-Carlo return, which is unbiased but noisy. `λ = 0.95` sits between.

![GAE on one recorded episode](imgs/rl_p5_gae.png)

*Figure 5.2 (the same seed-3 episode as Section 4.5, 27 decisions; the critic's values run from 31.6 at the start to 29.0 at the end, the advantages have mean 0.55 and standard deviation 0.72): on one recorded get-up episode, the critic's value (top, middle) and the advantage (bottom). Positive advantages (green) mark decisions that did better than the critic expected. The values are from the final checkpoint's critic; the rollout in training uses the same recursion.*

Advantages are then **normalised over the whole batch** (`(A − mean) / (std + 1e-8)`). This keeps the scale of the gradient steady when reward magnitudes change.

### 5.4 The clipped policy loss

**Equation 5.1: the PPO loss (`rl/ppo_getup.py` lines 131–138).** The policy ratio compares the new policy with the one that collected the data:

$$r_t(\theta) = \exp\big(\log \pi_\theta(a_t|s_t) - \log \pi_{\text{old}}(a_t|s_t)\big)$$

The loss has three parts, averaged over a minibatch:

$$L = \underbrace{-\,\mathbb{E}_t\!\left[\min\!\big(r_t\,\hat{A}_t,\; \operatorname{clip}(r_t,\,1-\epsilon,\,1+\epsilon)\,\hat{A}_t\big)\right]}_{\text{policy}} \;+\; 0.5\,\underbrace{\mathbb{E}_t\!\left[(V_\theta(s_t) - \hat{R}_t)^2\right]}_{\text{value}} \;-\; 0.003\,\underbrace{\mathbb{E}_t\!\left[H(\pi_\theta(\cdot|s_t))\right]}_{\text{entropy}}$$

with $\epsilon = 0.2$. $\hat{A}_t$ is the advantage from Section 5.3, normalised to mean 0 and standard deviation 1 over the batch. The clip is the point of PPO: once a ratio moves outside $[0.8, 1.2]$ in the direction the advantage favours, the gradient stops. Worked number: if $r = 1.3$ and $\hat{A} = +1$, the two terms are $1.3$ and $1.2$, so the minimum is $1.2$. The policy gets no extra credit for pushing the ratio past $1.2$. The entropy term keeps the spread from collapsing too early.

Let the probability ratio be

```
ratio_t = π_new(a_t | o_t) / π_old(a_t | o_t) = exp(log π_new − log π_old)
```

The clipped surrogate objective is

```
L_policy = − mean_t  min( ratio_t · A_t ,  clip(ratio_t, 1 − ε, 1 + ε) · A_t )      with ε = 0.2
```

![Clipped objective](imgs/rl_p5_clip.png)

*Figure 5.3: the per-sample objective as a function of the ratio. With a positive advantage, the objective stops increasing once the ratio passes 1.2, so the update cannot gain by pushing a good action too far. With a negative advantage, the same happens below 0.8.*

The effect is that the optimiser has no incentive to move the policy by more than about 20 % per action probability in one update. This is what makes several epochs on the same data safe.

**Equation 5.3: the value target** (`rl/ppo_getup.py` line 116). The critic is trained to predict the return. Its target is the advantage plus the critic's own estimate:

$$\hat{R}_t = \hat{A}_t + V(s_t)$$

This is the value loss's target in Equation 5.1. Worked number: if the advantage at a decision is $+0.55$ and the critic said $V = 31.6$, the target is $32.15$. The critic is pulled toward that number, so its error shrinks over training.

*Code as it stands at commit f883830 (these files have no uncommitted changes). Lines may move; comments marked `# box:` are added here.*

> **Code box 5.4: the update in `rl/ppo_getup.py`** (GAE at lines 113 to 116, clipped loss at lines 130 to 138, learning-rate rule at lines 148 to 151; abridged)
>
> ```python
> # GAE, run backwards over the rollout (box: the advantage of step t)
> delta = B_rew[t] + args.gamma * nv * nonterm - B_val[t]
> lastgae = delta + args.gamma * args.lam * nonterm * lastgae
> adv[t] = lastgae
> ret = adv + B_val                                       # box: the value target
> f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)   # box: normalise over the batch
>
> # one minibatch step
> nlogp = d.log_prob(f_act[mb]).sum(-1)
> ratio = (nlogp - f_logp[mb]).exp()                      # box: pi_new / pi_old
> s1 = ratio * f_adv[mb]
> s2 = ratio.clamp(1 - args.clip, 1 + args.clip) * f_adv[mb]
> pl = -torch.min(s1, s2).mean()                          # box: clipped policy loss
> vl = ((v - f_ret[mb]) ** 2).mean()                      # box: value loss
> loss = pl + 0.5 * vl - args.ent * ent                   # box: entropy bonus
>
> # once per epoch (box: the KL is averaged over the epoch)
> if kl > 2.0 * args.kl_target:
>     lr = max(1e-5, lr / 1.5)                            # the policy moved too far: smaller steps
> elif kl < 0.5 * args.kl_target:
>     lr = min(args.lr_max, lr * 1.5)                     # too little movement: larger steps
> ```
>
> **In plain words.** GAE walks backwards through the rollout, so each step's advantage includes the rewards after it. The policy loss keeps the ratio inside the clip, so no single update can gain by moving far. The value loss trains the critic toward the return target. The learning rate changes once per epoch, depending on how far the policy moved.

### 5.5 The value loss and the entropy bonus

The critic is trained by regression onto the return target:

```
L_value = mean_t ( V(o_t, p_t) − ret_t )²
```

The entropy of a Gaussian policy is `Σ_i (½ log(2πe σ_i²))`, summed over the three action dimensions. The loss subtracts a small multiple of it, which rewards keeping some randomness:

```
L_total = L_policy + 0.5 · L_value − 0.003 · entropy
```

The coefficients are the code's defaults and the final run's values (`--ent 0.003`). The value coefficient is 0.5. The gradient is clipped to a global norm of 1.0 before each Adam step.

Note that the actor and critic share one optimiser and one loss. The critic's gradient does not reach the actor's output layer, because the actor and critic are separate networks (Part 1, section 1.3).

### 5.6 The adaptive learning rate

**Equation 5.2: the learning-rate rule** (`rl/ppo_getup.py` lines 148–151), with the KL target $\kappa = 0.012$ and the cap $\eta_{\max}$:

$$\eta \leftarrow \begin{cases} \max(10^{-5},\; \eta / 1.5) & \text{if } \overline{\mathrm{KL}} > 2\kappa \\ \min(\eta_{\max},\; 1.5\,\eta) & \text{if } \overline{\mathrm{KL}} < 0.5\,\kappa \\ \eta & \text{otherwise} \end{cases}$$

$\overline{\mathrm{KL}}$ is the average over the minibatches of the update of the KL divergence between the old and new policies. Worked number: with $\kappa = 0.012$, a measured KL of $0.030$ is above $2\kappa = 0.024$, so a learning rate of $3\times10^{-4}$ becomes $2\times10^{-4}$. A KL below $0.006$ would raise it by $1.5\times$ up to the cap.

PPO normally uses a fixed step size. Here the learning rate is adjusted from a KL estimate, the average change of the policy in one update:

```
KL ≈ mean_t ( log π_old(a_t|o_t) − log π_new(a_t|o_t) )
```

After each epoch:

- if `KL > 2 × 0.012`, the learning rate is divided by 1.5 (the policy moved too much);
- if `KL < 0.5 × 0.012`, it is multiplied by 1.5 (too little movement);
- otherwise it is unchanged. The rate stays between `1e-5` and `lr_max`. The default `lr_max` is 5e-4, but the final run's stored value is 3e-4 (`lr_max` in its `args`).

![Learning-rate rule](imgs/rl_p5_lr_rule.png)

*Figure 5.4: the multiplier as a function of the measured KL. The green band is the dead zone where nothing changes.*

Two details to know. The KL is averaged over all minibatches so far in the iteration, not only the current epoch (the list `kls` is not reset between epochs). And the Adam learning rate starts at `--lr`, which is 3e-4 by default; the final checkpoint's stored value is `1.5e-4`.

### 5.7 The hyperparameters, what they control, and their values

| Argument | Default | Final run (from `args`) | Controls |
|---|---|---|---|
| `--horizon` | 48 | 48 | decisions per environment per iteration |
| `--workers` × `--envs_per_worker` | 8 × 32 | from args | parallel environments |
| `--epochs` | 5 | 5 | passes over each rollout |
| `--minibatches` | 8 | 8 | minibatch count (samples per step = 12 288 / 8 = 1 536) |
| `--gamma` | 0.995 | 0.995 | how far ahead the critic and advantages look |
| `--lam` | 0.95 | 0.95 | GAE bias–variance trade-off |
| `--clip` | 0.2 | 0.2 | ε in the clipped objective |
| `--ent` | 0.003 | 0.003 | exploration pressure |
| `--lr` | 3e-4 | 1.5e-4 | starting Adam learning rate |
| `--lr_max` | 5e-4 | 3e-4 | upper bound for adaptive learning rate |
| `--kl_target` | 0.012 | 0.012 | target step size for the adaptive rule |
| `--actor_hidden` | 128 128 | 128 128 | actor width and depth |
| `--critic_hidden` | 256 256 | 256 256 | critic width and depth |
| `--freeze_norm` | 0.5 | (default) | fraction of iterations that update the normalisers |

The final checkpoint's `args` is the source of truth. Print it (Part 1, section 1.10) before reproducing the run.

### 5.8 Reading the numbers during training

Each iteration prints and logs quantities that map to the PPO terms:

| Quantity | What it measures | Healthy range |
|---|---|---|
| `kl` | size of the policy change this iteration | near `kl_target` (0.012) |
| `lr` | current learning rate after adaptation | stable, not pinned at the bounds |
| `std` (the mean of `exp(log_std)`) | exploration size | slowly decreasing |
| `vloss` | critic error on the return target | falling, then flat |
| `ret` / success | the task itself | rising |

If `kl` is always above `2 × kl_target` and the learning rate sits at `1e-5`, the policy is changing too fast for the data. If `kl` is always near zero and the rate sits at `lr_max`, learning is too slow.

### 5.9 Discount and lambda, in numbers

Part 4, section 4.10 defined the discount $\gamma$. PPO uses a second parameter, $\lambda$ (`lam` in `rl/ppo_getup.py`, 0.95 in the final run), inside the advantage estimate of Part 5, section 5.3. $\lambda$ decides how many future decisions the advantage uses in practice:

| Quantity | Formula | Value in the final run | Meaning |
|---|---|---|---|
| discount horizon | $1/(1-\gamma)$ | 200 decisions (20 s) | how far ahead the return cares |
| GAE horizon | $1/(1-\lambda)$ | 20 decisions (2 s) | how far ahead the advantage mixes its estimates |
| discount over one get-up | $\gamma^{27}$ | 0.87 | how much a stand at decision 27 is worth from decision 0 |

The rollout is 48 decisions long (`horizon` in the final run, 4.8 s). An advantage at decision 40 can only use the decisions that remain in the rollout, and the code bootstraps the rest from the critic's value (Part 5, section 5.2). A longer horizon means fewer truncated estimates but more samples per update.

Exercise: if you raise $\lambda$ from 0.95 to 0.99, how many decisions does the GAE horizon cover? Why would that make the advantage estimate noisier?

### 5.10 Exercise: one PPO ratio and one learning-rate step

1. The old log-probability of an action was `−1.20`, and the new one is `−1.00`. The ratio is `exp(−1.00 − (−1.20)) = exp(0.2) ≈ 1.22`. With advantage `+1` and `ε = 0.2`, the clipped term is `min(1.22 × 1, 1.2 × 1) = 1.2`. The objective is capped even though the ratio is 1.22.
2. If `KL = 0.03` after an epoch, that is above `2 × 0.012 = 0.024`, so the learning rate changes from `1.5e-4` to `1.5e-4 / 1.5 = 1.0e-4`.
3. For one step with `r = 1`, `V(s_t) = 2`, `V(s_{t+1}) = 3`, `d_t = 0`, `γ = 0.995`: `δ = 1 + 0.995 × 3 − 2 = 1.985`.

### 5.11 Checkpoint for Part 5

1. Why does PPO clip the ratio instead of only penalising large updates?
2. Why is the action stored before clipping, and why does that matter for `act_pen`?
3. What does `λ = 0` change in the advantage, and what does it cost?
4. Why are the advantages normalised over the batch?
5. What does a KL estimate above `2 × kl_target` cause the code to do, and what is the risk of leaving it that way?

</details>

<details open>
<summary> <b>Part 6: Running training, reading the logs, and resuming</b></summary>

### 6.1 What a training run is

A run is one call to `rl/ppo_getup.py`. It starts `N` simulator workers, runs `--iters` iterations of the loop from Part 1, and writes everything into one folder (`--out`). Nothing else is kept: the folder is the only record of the run. So the first rule of training is to give every run its own `--out` folder and to keep it.

![Run lifecycle](imgs/rl_p6_lifecycle.png)

*Figure 6.1: what a run reads and writes. Pay attention to the two highlighted boxes at the bottom: a warm start with `--init`, and a new run into an old folder, which overwrites `log.csv`.*

### 6.2 Before a long run: the smoke test

Always run a short test first. It takes only a short time, and it catches install, path, and argument errors before you commit hours of compute:

```bash
cd tars_rl
uv run python rl/ppo_getup.py --iters 2 --workers 2 --envs_per_worker 4 \
    --out runs/smoke --print_every 1 --save_every 1
cat runs/smoke/log.csv
```

Check three things: the command ends without a traceback, `log.csv` has one row per iteration, and `last.pt` exists. The returns will be `nan` in these first rows. That is expected (see 6.4), not a bug.

### 6.3 The commands

| Command | Purpose |
|---|---|
| `uv run python rl/ppo_getup.py --help` | list every argument and its default |
| `uv run python rl/ppo_getup.py --iters 2 ... --out runs/smoke` | smoke test (6.2) |
| `uv run python rl/ppo_getup.py --iters 150 --workers 4 --envs_per_worker 8 --out runs/my_run` | a medium run; this is the run in Figure 6.2 |
| `uv run python rl/ppo_getup.py --iters 500 --out runs/my_final --env_kw '<json>'` | the full run shape; put the environment overrides from the checkpoint's `args` (Part 1, section 1.10) in `--env_kw` |

The default is 8 workers × 32 environments = 256 environments, which is what the final checkpoint used. On a laptop with few cores, use the smaller shapes above.

Two arguments need care:

- `--env_kw` takes a JSON string. A quoting error here is silent in some shells, so copy the JSON exactly from `args`.
- `--seed` fixes the random streams, but parallel workers and floating-point order make runs with the same seed differ slightly. Compare runs by their curves, not by their last digit.

### 6.4 What the printed lines mean

Every `--print_every` iterations (and on iteration 1), the script prints a summary. The real output of the 150-iteration run is:

```
it   50 dec   0.08M t    72s ret    561.9 succ 0.00 (orig 0.00 cal 0.00 | back 0.00 front 0.00 lean 0.00) tsucc   nans up_end 0.03 std 0.51 lr 5.0e-04 kl 0.0085
```

| Field | Meaning |
|---|---|
| `it` | iteration number |
| `dec` | decisions collected so far, in millions (`0.08M` = 80 000 decisions) |
| `t` | wall-clock seconds since the start |
| `ret` | mean episode return over the last 600 finished episodes |
| `succ` | fraction of those episodes that reached a stable stand |
| `orig`, `cal` | success on the two simulator plants (Part 1, section 1.2) |
| `back`, `front`, `lean` | success by starting pose |
| `tsucc` | mean time to first stable stand, over successful episodes |
| `up_end` | fraction of episodes ending with the body upright |
| `std` | mean exploration std (Part 3, section 3.5) |
| `lr` | learning rate after this iteration's adaptation (Part 5, section 5.6) |
| `kl` | policy change measured in this iteration (Part 5, section 5.6) |

Two points explain the `nan` values seen early:

1. **An episode is 120 decisions long, but the horizon is 48.** A rollout collects 48 decisions per environment, so no episode can finish in the first two iterations. The statistics are empty, so the mean is `nan`. The return first appears at about iteration 3.
2. **`tsucc` is `nan` until a success happens.** It is averaged only over successful episodes.

### 6.5 The log file

`log.csv` has one row per iteration, with these columns:

| Column | Same as printed field | Notes |
|---|---|---|
| `iter` | `it` | 1 to `--iters` |
| `decisions` | `dec` | exact count, not millions |
| `time` | `t` | seconds |
| `mean_ret`, `succ`, `tsucc`, `up_end`, `std`, `lr`, `kl` | same | |
| `succ_orig`, `succ_cal` | `orig`, `cal` | `nan` if no episode of that kind finished |
| `succ_back`, `succ_front`, `succ_lean` | `back`, `front`, `lean` | |
| `vloss` | not printed | mean critic loss over the iteration's minibatches |

Load it with pandas or the standard library. The figure below is made from exactly this file.

![A real training log](imgs/rl_p6_curves.png)

*Figure 6.2: a real 150-iteration run on 4 workers × 8 environments, seed 0 (`runs/part6_run/log.csv` in this repo). The return rises from about 370 to 694. Success stays at zero: 0.23 M decisions is far too few for the get-up to succeed, and the final checkpoint used about 6 M.*

How to read this run:

- **The return rises before success appears.** The potential (Part 4) pays for getting closer to upright, so the return can climb while no episode yet reaches a stable stand. A rising return alone is not evidence of success. Always check `succ`.
- **`kl` rises during the run.** It is 0.007 at iteration 1, 0.011 at iteration 3, and 0.020 at iteration 150. It is close to the target (0.012) early on and well above it at the end, so the adaptive rule is not holding it at the target in this run.
- **The learning rate is 5e-4 from the first logged iteration to the end.** That is the default cap, so the rate was never below the cap in this log. The log does not show what set it. Before you draw a conclusion, read the rule in `rl/ppo_getup.py` (lines 146 to 153) and check it against the `kl` column. A rate stuck at the cap means the cap, not the data, may be setting the pace.
- **`std` falls slowly, from 0.55 to 0.43.** At this stage the policy is still exploring a lot. Compare with the final checkpoint, whose std was 0.02 to 0.04 (Part 3).
- **The critic loss is not monotone.** It is 1346 at iteration 1, 2755 at iteration 50, and 840 at iteration 150. The value estimate has not settled by the end of this short run, so the advantages are still noisy.

### 6.6 Checkpoints: `last.pt` and `best.pt`

The script writes two files:

| File | When | What it holds |
|---|---|---|
| `last.pt` | every `--save_every` iterations (default 20), and at the final iteration | the newest weights |
| `best.pt` | at every save from iteration 20 onward where the success rate is at least the best so far | the checkpoint with the highest success |

> **Caution about `best.pt`:** the test is `score >= best`, with `≥`, not `>`. While success is zero, every save ties the best, so `best.pt` is overwritten each time and always equals `last.pt`. In this repo's 150-iteration run, both files hold iteration 150. Do not pick a checkpoint by `best.pt` until success is above zero, and check the iteration stored in the file.

To see which iteration a checkpoint holds, read its `it` key (Part 1, section 1.9).

### 6.7 Warm starts with `--init`, and what they do not restore

`--init old.pt` starts a new run from an old checkpoint. Read the code before relying on it (`rl/ppo_getup.py`, the `if args.init:` block):

| Restored from the checkpoint | Not restored |
|---|---|
| network weights (`net`) | Adam optimiser state (momentum and variance estimates start empty) |
| observation and privileged normalisers | the iteration counter (the new run starts at 1 again) |
| `log_std`, unless `--reset_std 1` | the learning rate, which starts at `--lr` again |
| | the old `log.csv` (the new run overwrites it) |

Practical consequences:

1. **Use a new `--out` folder for a warm start.** The new `log.csv` replaces the old one. Copy the old log before starting if you want to keep it.
2. **Expect a short disturbance.** The optimiser's first steps have no momentum history, so the first few iterations can move the policy more than usual. Check `kl` during the first iterations.
3. **The normalisers resume updating.** The `freeze_norm` schedule uses the iteration counter, which restarts at 1, so the statistics update again for the first half of the new run. This shifts the inputs the policy sees. If you want them frozen, set `--freeze_norm 0`.
4. **The `args` of the new run are the ones that matter for reproduction.** The checkpoint stores the old run's `args`, and the new file stores the new ones. Record both.

### 6.8 Stop criteria during training

Stop a run early (Ctrl-C is safe; the last saved checkpoint remains) if:

- `kl` stays above `2 × kl_target` for many iterations and `lr` sits at its minimum (`1e-5`): the policy is changing too fast for the data;
- `mean_ret` is flat for a long stretch while `vloss` keeps falling: the critic is fitting, the policy is not improving;
- `std` collapses toward zero early: exploration has stopped before the task is learned;
- the process dies with a traceback from a worker: check the message before restarting, because a restart with the same arguments will usually fail the same way.

### 6.9 Choosing workers and time per run

Training runs simulator copies in parallel. Two settings decide how much of the machine is used:

- `--workers`: the number of worker processes. Each one runs its own simulators.
- `--envs_per_worker`: the number of simulator copies in each worker.
- `--threads`: passed to `torch.set_num_threads` in the main process (default 2, `rl/ppo_getup.py` line 35).

The rule is that `workers × threads` should not exceed the number of cores, or the processes fight for the CPU. The code's defaults (8 workers, 32 environments per worker) are a large machine's settings. Do not use them on a small machine without checking.

Measured on the machine used for this document (8 cores, `nproc`): the 150-iteration run in Part 6 used 4 workers with 8 environments each. Its log (`runs/part6_run/log.csv`, the `time` column) reads 208.3 seconds at iteration 150. That is about 1.4 seconds per iteration. A 500-iteration run would take about 700 seconds, or 12 minutes. This is an extrapolation from the 150-iteration run.

| Setting | Value used | Effect |
|---|---|---|
| workers | 4 | more workers means more simulation per second, until the cores are full |
| environments per worker | 8 | more environments give more samples per iteration, and each iteration takes longer |
| threads | 2 | the main process's PyTorch threads |

Exercise: from the log, compute the mean time per iteration. Then estimate the time for 800 iterations (the code's default `--iters`) with the same settings.

### 6.10 Exercise: read a run in five minutes

1. Run the smoke test (6.2). Open `runs/smoke/log.csv` and confirm there is one row per iteration.
2. Using Figure 6.2, find the iteration where `mean_ret` first exceeds 500. Give the `dec` count at that point.
3. Explain why `lr` is at `5e-4` in most rows, using Part 5, section 5.6.
4. Predict what would happen to `best.pt` if `succ` rose to 0.1 at iteration 60 and stayed at 0.1 until the end. Check your answer by reading the test in 6.6.

### 6.11 Worked example: make one change and measure it

This example follows the full cycle once: choose a change, run it, measure it, and decide. It uses one change, the time cost of the reward. Steps 1 to 3 were run on the machine used for this document. Steps 4 to 6 are written in the form they should take, but they were not run for this section, because a 150-iteration run takes about 3.5 minutes and an evaluation takes longer. Run them yourself and record the results.

**Step 1: save the baseline settings.** Print the environment overrides of the final run, from the checkpoint (Section 1.10):

```bash
cd tars_rl
.venv/bin/python -c "import torch; ck=torch.load('checkpoints/getup_ppo_c3/final_it500.pt', weights_only=False); print(ck['args']['env_kw'])"
```

The output is the JSON string of the final run:

```text
{"reward_mode":"v2","continue_after_success":false,"act_pen":0.3,"obs_q_mode":"cmd","imu_clip":true,"vel_cap":7.5,"vel_pen":0.03,"p_weak":0.25}
```

**Step 2: choose one change.** The time cost is 0.01 per base step, so 0.05 per decision (Section 4.4). Changing it to 0.02 doubles the pressure to finish sooner. Add the key to the JSON, and keep everything else the same, so the comparison tests that one change:

```json
{"reward_mode":"v2","continue_after_success":false,"act_pen":0.3,"obs_q_mode":"cmd","imu_clip":true,"vel_cap":7.5,"vel_pen":0.03,"p_weak":0.25,"time_cost":0.02}
```

Before training, check that the override reaches the environment. This line was run and printed `0.02` (changed) and `0.01` (default):

```bash
.venv/bin/python -c "import sys; sys.path[:0]=['sim','rl']; from getup_env import GetupEnv; print(GetupEnv(seed=0, time_cost=0.02).cfg['time_cost'])"
```

**Step 3: run the smoke test with the change.** This was run and finished in about 8 seconds:

```bash
.venv/bin/python rl/ppo_getup.py --iters 2 --workers 2 --envs_per_worker 4 --threads 2 \
    --out runs/tut_smoke --print_every 1 --save_every 1 --env_kw '<the JSON from step 2>'
```

The first rows of `log.csv` have `nan` for the return and success, as Section 6.4 explains. That is the expected result, not a failure.

**Step 4: run the baseline and the change, with the same settings.** Use the same command twice, changing only the `--env_kw` string and the output folder:

```bash
.venv/bin/python rl/ppo_getup.py --iters 150 --workers 4 --envs_per_worker 8 --seed 0 \
    --env_kw '<JSON from step 1>' --out runs/tut_base
.venv/bin/python rl/ppo_getup.py --iters 150 --workers 4 --envs_per_worker 8 --seed 0 \
    --env_kw '<JSON from step 2>' --out runs/tut_time_cost
```

Both runs use the same seed, workers, and iteration count, so the comparison is paired. On the machine of Section 6.9, each takes about 3.5 minutes.

**Step 5: read the curves.** Compare the two `log.csv` files column by column, using the field meanings in Section 6.4. Look at `mean_ret`, `tsucc` (should fall if the change works), `succ`, `kl`, and `lr`. At 150 iterations, `succ` is usually still zero, so the training curves can show only that the change trains at all. The real test is step 6.

**Step 6: evaluate on fixed seeds.** Evaluate each final checkpoint with the same command, following Section 7.4:

```bash
.venv/bin/python rl/eval_getup.py --policy runs/tut_time_cost/last.pt --n 12 --T 30 --procs 6 \
    --out runs/tut_time_cost_eval.md
```

Run the same command on `runs/tut_base/last.pt` for the baseline. Then apply the acceptance rule of Section 7.9, written before the run.

**Step 7: decide and record.** A difference between two runs with one seed is not evidence (Section 7.7: 12 episodes give wide intervals). Repeat the comparison with at least two more seeds before you accept the change. Record the commit, the seed, the JSON, the command, and the output table, following Section 12.7.

### 6.12 Checkpoint for Part 6

1. What are the two rules for keeping a run's output safe?
2. Why do the first iterations print `nan` for the return?
3. What does `score >= best` do when success is zero for every save?
4. What does `--init` restore, and what does it not?
5. Why does a warm start into the same folder lose the previous `log.csv`?

</details>

<details open>
<summary> <b>Part 7: Evaluation on fixed seeds</b></summary>

### 7.1 Why evaluate separately from training

The training log (Part 6) reports the return on the episodes the policy just collected, with exploration noise on, under the training randomisation. That number answers "is training working?". It does not answer "is this policy good enough to put on the robot?". For that you need:

- a **fixed set of conditions**, so two policies face the same robots;
- **deterministic actions** (the mean, no sampling);
- **conditions the training did not cover**, to see where the policy breaks.

`rl/eval_getup.py` does this. Evaluate every candidate checkpoint with it before deploying, and do not use training numbers for the decision.

### 7.2 What the script compares

The script runs two controllers on the same episodes:

| Controller | What it is | Where it runs |
|---|---|---|
| `keyframes (firmware)` | the supervisor in `tars_ctrl.c`: CMA keyframes, a three-stage finish (`GETUP2A` to `GETUP2C`, Section 10.11), and up to 3 attempts (`max_attempts`, `main/boards/tars/tars_ctrl.h` line 75) | the C code that is on the robot |
| `<checkpoint>` | the trained actor network, acting every 0.1 s, using the mean action | Python, same as the exported C network will |

Using the firmware controller as the baseline matters. It is the thing the policy must beat to be worth deploying.

For each episode the script fixes:

- **Plant**: `orig` (the original simulator) or `cal` (the real-calibrated one, with the fitted servo, a 15.7 ms command delay, and IMU lag). The calibrated plant is fitted to the real servos (`calib/servo_fit_v1.json`).
- **Start pose**: `back`, `front`, or `random`. The random start picks one of six draws from the `kinds` list (`sim/tars_env.py`, line 297): back twice, front twice, and the two lean kinds. The lean kinds are set at a 25° to 70° tilt, but they are not held. The 150-step settle in `reset()` (line 321) lets them fall flat before the policy acts, so after reset they lie on their back or front, the same as the other two.
- **Seed**: seeds `6000` upward (`--seed0`). The same seed gives the same plant randomisation and the same start pose for both controllers, so the comparison is paired.

**Success** is the environment's own test (Part 4, section 4.4): the body upright, still, and the arms at the nominal pose, held for 1 second. The episode horizon is `--T` (default 30 s), longer than the 12 s training episode, so a slow recovery is still counted.

![Evaluation results](imgs/rl_p7_eval.png)

*Figure 7.1: left, nominal conditions (12 episodes per cell) for the policy and the firmware keyframes, with 95 % Wilson intervals. Right, the policy under the calibrated plant, 36 episodes per condition (all three start poses), with the stress conditions described in 7.5.*

![Figure 7.2: a successful nominal stand (seed 6000, calibrated plant, back start). The policy's frames at 0, 0.8 and 1.6 s, and the stand at 2.3 s. The table in 7.5 averages across seeds, so single episodes differ a little.](imgs/rl_p7_stand_sim.png)

*Figure 7.2: a successful nominal stand (seed 6000, calibrated plant, back start, randomisation off; it stands at 2.3 s). The policy's frames at 0, 0.8 and 1.6 s, and the stand at 2.3 s. The table in 7.5 averages across seeds, so single episodes differ a little.*

![The four start poses in the simulator](imgs/rl_p7_lean_starts_sim.png)

*Figure 7.2b: the four start poses as the policy first sees them, rendered in the simulator after `reset()`. From left: back, front, the forward lean, the backward lean. The leans were set at 25° to 70°, but they fall flat during the 0.3 s settle (`sim/tars_env.py`, line 321), so all four frames show a lying robot. Figure 1.2 shows three of them; this strip adds the second lean.*

### 7.3 The metrics the table reports

`eval_getup.py` prints a markdown table, one row per plant, start pose, and controller:

| Column | Meaning |
|---|---|
| `success <=12 s` | fraction of episodes that stand within 12 s (the training episode length) |
| `success <=30 s` | fraction that stand within the horizon `--T` |
| `time to stand (mean / median)` | seconds to first stable stand, over successful episodes only |

Read the two success columns together. A policy that succeeds only after 20 s is much less useful than one that succeeds within 3 s, even though both count as successes at 30 s.

### 7.4 The commands

```bash
cd tars_rl
# a small evaluation on 6 processes (the run time depends on the machine):
uv run python rl/eval_getup.py --policy checkpoints/getup_ppo_c3/final_it500.pt \
    --n 12 --T 30 --procs 6 --out runs/part7_eval.md

# the same with a stress condition, calibrated plant only:
uv run python rl/eval_getup.py --policy checkpoints/getup_ppo_c3/final_it500.pt \
    --n 12 --T 30 --procs 6 --plants cal --stress slow --out runs/part7_stress_slow.md
```

`--n` is the number of episodes per cell. `--out` writes the table to a file, relative to `tars_rl/`. The default `--n` is 60, which is the number to use for a decision (7.7).

### 7.5 Results for the final checkpoint

**Nominal conditions, 12 episodes per cell, success within 30 s:**

| Plant | Start | Trained policy | Firmware keyframes |
|---|---|---|---|
| cal | back | 12/12 (100 %) | 10/12 (83 %) |
| cal | front | 12/12 (100 %) | 10/12 (83 %) |
| cal | random | 11/12 (92 %) | 11/12 (92 %) |
| orig | back | 12/12 (100 %) | 12/12 (100 %) |
| orig | front | 12/12 (100 %) | 12/12 (100 %) |
| orig | random | 10/12 (83 %) | 11/12 (92 %) |

Mean time to stand, across the six nominal cells (the cell means in `runs/part7_eval.md`): about **2.3 s for the policy** (1.9 to 3.1 s by cell), against about **9.7 s for the firmware keyframes** (7.7 to 11.2 s by cell). The speed difference is large and consistent across cells.

**Stress conditions, calibrated plant, 36 episodes each (all three start poses), success within 30 s:**

| Condition | What it changes | Training range? | Policy |
|---|---|---|---|
| nominal (cal) | none | inside | 35/36 (97 %) |
| `weak` | servo torque scale 0.80 to 0.95 | **inside** (see 7.6) | 35/36 (97 %) |
| `slow` | command delay 32 ms ± 6 ms, IMU lag 3 ± 1 samples | **outside** (training: about 12 to 20 ms, lag 0 to 2) | 35/36 (97 %) |
| `comb` | centre of mass 10 mm backward in x | **outside** (training: ±6 mm in x) | 36/36 (100 %) |
| `com` | centre of mass 10 mm forward in x, 4 mm up | **outside** (training: ±6 mm in x) | 36/36 (100 %), run in this revision (section 7.6) |

The `com` condition (10 mm forward) was run in this revision; the result is in section 7.6.

![Figure 7.3: the training range (blue, grey) against each stress condition (orange). The weak case lies inside the training range; slow and comb lie outside it.](imgs/rl_p7_ranges.png)

*Figure 7.3: the training range (blue, grey) against each stress condition (orange). The weak case lies inside the training range; slow and comb lie outside it.*

### 7.6 A correction to the script's comment

The `STRESS` table in `rl/eval_getup.py` says its conditions are "NOT seen in training". That is true for `slow`, `com`, and `comb`, but not for `weak`. The calibrated training plant uses a torque range of 0.80 to 1.0 on 25 % of episodes (`p_weak = 0.25` in the final run's `args`). The `weak` condition (0.80 to 0.95) is therefore inside the training range, and its result is a check on a training condition, not a generalisation test.

The result for `weak` is still useful, but do not count it as evidence of robustness beyond training. The script's comment has been corrected (a comment-only change in `rl/eval_getup.py`): it now says that `weak` lies inside the training range, and that `slow`, `com`, and `comb` lie outside it.

The `com` run (centre of mass 10 mm forward, outside the training range) was added in this revision, with 12 episodes from each of back, front, and random starts (36 in total, calibrated plant, seeds 6000 onward; output in `runs/part9_stress_com.md`). Every episode succeeded within 12 s, and the mean time to stand was 2.4 s (back), 2.3 s (front), and 2.7 s (random). With 36 of 36, the Wilson 95 % lower bound is about 0.90, so the test shows the policy handles this shift well at this sample size, not that it never fails. The other conditions are in the table in section 7.2.

### 7.7 How many episodes you need

The success rate of a policy is an estimate from a finite sample. With 12 episodes, the estimate is loose. For example, 9/12 (75 %) has a 95 % Wilson interval of about 47 % to 91 %.

The rule of thumb for an interval of about ±5 % around a rate near 95 % is about 75 episodes per cell:

```
half-width ≈ 1.96 × sqrt( p(1 − p) / n )
p = 0.95, n = 75   →   half-width ≈ 0.05
```

This is why the figure's nominal comparison is not conclusive. Pooled over all six cells, the policy succeeded 69 of 72 times, with an interval of 88.5 % to 98.6 %. The keyframes succeeded 66 of 72 times, with an interval of 83.0 % to 96.1 %. The intervals overlap, so this sample does not show that the policy is more reliable than the keyframes. It does show the speed difference clearly, because time-to-stand has much less variance.

### 7.8 Reading the policy's failures

When a cell has failures, look at the episodes, not only the count:

- **Failed to stand at all.** Replay the episode and render it. `view_walk.py` drives the walking controller, not this policy, so you will need a get-up replay. The short trace in Part 2, section 2.9, is a template for recording one.
- **Stood, then fell.** The success test requires 1 s of stability, so a fall after a brief stand is a failure. This is the reward-hacking pattern from Part 4, section 4.7.
- **Stood, but slowly.** A high time-to-stand with success still counted means the time cost is not strong enough.

![Figure 7.4: a failed episode from the evaluation (seed 6000, random start, calibrated plant, randomisation on). The robot does not reach a stable stand within 30 s and ends on its side. This is the failure type in 7.8, first bullet.](imgs/rl_p7_fail_sim.png)

*Figure 7.4: a failed episode from the evaluation (seed 6000, random start, calibrated plant, randomisation on). The robot does not reach a stable stand within 30 s and ends on its side. This is the failure type in 7.8, first bullet.*

### 7.9 The rule for deciding whether a checkpoint is good enough

Write the acceptance rule before you run the evaluation, not after. A reasonable starting rule:

1. Run with `--n 60` or more, on both plants and all three start poses.
2. The policy's lower Wilson bound on success within 30 s must not fall below the keyframes' upper bound.
3. The policy must be faster to stand than the keyframes, on the same episodes.
4. Run the stress conditions, and report them separately. A failure under a condition outside the training range is a warning, not a rejection, unless the robot is expected to meet that condition.
5. Record the checkpoint name, the `--seed0`, `--n`, `--T`, and the output table with the commit.

### 7.10 Exercise: read the evidence

1. Compute the 95 % Wilson interval for 10/12. Is it different from the interval for 12/12? Write one sentence explaining your answer.
2. How many episodes per cell are needed for a half-width of about ±3 % at p = 0.95? Use `n = 1.96² × 0.95 × 0.05 / 0.03²`.
3. The `weak` stress row shows 35/36. Using 7.6, say whether it tests the policy outside its training range.
4. Name one reason the policy's time-to-stand could be faster while its success is no better than the keyframes.

### 7.11 What the simulator leaves out, and what the calibrated plant adds

Section 7.2 and the calibrated plant (Section 10.8) make the simulator closer to the robot. This section lists what is still different. The randomisation is in `sim/tars_env.py`, in the `_randomize` method (lines 174 to 250), and the calibrated settings are in `calib/eval_cal.py` (lines 25 to 28).

| Quantity | What the simulator does | Where in the code |
|---|---|---|
| ground friction | randomised per episode | `_randomize`, around line 194 |
| servo gains | scaled by 0.8 to 1.25 (the gains follow the supply voltage) | lines 207–217 |
| servo damping and joint friction | scaled by 0.8 to 1.25 | lines 220–225 |
| servo torque | scaled with the supply voltage (the comment says 4.5 to 6.3 V) | lines 207–209 |
| centre of mass | torso moved by up to ±6 mm in x and z, ±2 mm in y | line 203 |
| command delay | 15.7 ms in the calibrated plant, with ±4 ms jitter | `calib/eval_cal.py` line 27 |
| IMU lag | 1 sample of 10 ms, with ±1 sample jitter | `calib/eval_cal.py` line 28 |
| battery (torque scale) | 1.15 to 1.42 in the calibrated plant | `calib/eval_cal.py` line 25 |
| pushes (evaluation) | a push with probability 0.25 per second, when a push is requested | `calib/eval_cal.py` lines 33–34 |

**What is not modelled.** A search of `sim/tars_env.py` found no temperature or heating term, so servo heating and its effect on torque are absent. The simulator also has no model of wear over many runs, of a changing floor, or of a battery that sags during a single get-up beyond the torque scale above.

**How the calibrated plant was fitted.** The servo parameters (`kp`, `kd`, `arm`, `tau`, `fric`) and the command delay were fitted to recorded data (`calib/servo_fit_v1.json`). The fit cost was 26.72, against 58.63 before fitting. The file does not record what the cost is measured in, so the two numbers show that the fit improved, not by how much the simulator now matches the robot.

**What is still missing.** No real-robot get-up has been recorded in this repository. The sim-to-robot gate G4 (Part 8, section 8.5) has not been run. Until it is, every statement about the robot's behaviour rests on the simulator and the fitted parameters.

Exercise: list three differences from the table that could make a real get-up slower than the simulated one, and say for each which setting in the table you would change to test it.

### 7.12 Checkpoint for Part 7

1. Why must the evaluation use deterministic actions, not sampled ones?
2. Why do both controllers run on the same seeds?
3. What does success require, and why does the 30 s horizon matter?
4. Why is the `weak` stress not a generalisation test?
5. Why do the overlapping intervals on nominal conditions prevent a claim that the policy is more reliable?
6. Name two differences between the calibrated plant and the robot that the table in Section 7.11 does not cover, and say how you would test each one.

</details>

<details open>
<summary> <b>Part 8: Export to C, parity, and deployment</b></summary>

### 8.1 What the export does

The policy runs on the robot in C, so the trained PyTorch actor must be copied into a C header. `rl/export_getup_c.py` does this in three steps:

1. **Fold the observation normalisation into the first layer.** Training normalises each observation as `(o − μ) / σ`, where `μ` and `σ` are the running mean and standard deviation saved in the checkpoint (`onorm`). Instead of doing that on the robot, the script rewrites the first layer so it takes the raw observation:

   ```
   W1' = W1 / σ                 (each column divided by that input's σ)
   b1' = b1 − W1' · μ
   ```

   The two networks give the same answer for every observation. Only the arithmetic moves.

2. **Store the clip bounds.** Training clips each normalised observation to ±10 (`RunningNorm` in `rl/ppo.py`, line 25; Part 1, section 1.2). The folded network instead clamps the raw input to `lo = μ − 10σ` and `hi = μ + 10σ`, which is the same rule written in raw units.

3. **Write test vectors.** The script runs the policy in simulation and saves 96 observations with the actions the Python network produced for them. The C code must reproduce these.

The output is two headers:

| File | Contents |
|---|---|
| `tars_rl_getup_nn_weights.h` | the folded weights, the clip bounds, and a `tars_mlp_t` struct. The export script reports the weights as 80.5 KiB (20 611 float32 values); the text file itself is 310 KiB |
| `getup_nn_vectors.h` | 96 observations and their expected actions, for the host test |

The command:

```bash
cd tars_rl
uv run python rl/export_getup_c.py checkpoints/getup_ppo_c3/final_it500.pt runs/part8_export
```

Add `--board ../main/boards/tars` to copy the weights header into the firmware tree. Do not edit the header by hand: its first line says so, and a later re-export would overwrite the edit.

### 8.2 The firmware copy is identical

The repository already holds `main/boards/tars/tars_rl_getup_nn_weights.h`. Re-exporting the same checkpoint and comparing the two files byte for byte gives identical output:

```bash
cmp main/boards/tars/tars_rl_getup_nn_weights.h runs/part8_export/tars_rl_getup_nn_weights.h && echo IDENTICAL
```

Use `cmp`, not a visual check. A one-character difference (a different checkpoint, or an edit) changes the robot's behaviour without any warning.

### 8.3 Parity: does the C network compute the same numbers?

Parity means: for the same observations, the C code and the Python network give the same actions. The test compiles the portable C runtime (`main/boards/tars/tars_rl_core.c`) with the generated header, runs the 96 test observations, and compares each of the 288 outputs with the expected action. The repository holds the inputs (`getup_nn_vectors.h`), but **not** the host program that runs the comparison. The program was written for this document and is not committed. The result below was reproduced in this revision with a program of that kind, compiled from `tars_rl_core.c` and the current headers.

Result on the final checkpoint:

| Quantity | Value |
|---|---|
| test observations | 96 (288 outputs: 96 × 3) |
| maximum difference, C against the clipped Python reference | 4.0 × 10⁻⁷ |
| mean difference | 6.2 × 10⁻⁸ |

![Parity](imgs/rl_p8_parity.png)

*Figure 8.1: left, the C output against the Python reference (clipped to [-1, 1]) lies on the identity line to float32 precision. Right, the raw policy means: 19 of 288 (6.6 %) lie outside [-1, 1]. The robot clips them, so the training penalty `act_pen` is working but not fully.*

**A pitfall the test exposed.** The first comparison I made gave a maximum difference of 0.21, which looked like a real error. It was not. The Python reference (`load_policy` in `rl/evaluate.py`) returns the raw network output, while the C runtime clamps every output to [−1, 1], as the robot must. Comparing a clipped output with an unclipped reference makes every saturated action look wrong. Once the reference was clipped the same way, the difference fell to 4 × 10⁻⁷.

The lesson: state exactly what each side computes before deciding that a parity test failed. The firmware's clip is intended; the reference must include it too.

### 8.4 Where the network runs in the firmware

The firmware's control code is in `main/boards/tars/tars_ctrl.c` and `tars_ctrl.h`. The network is one of two get-up methods; the other is the CMA-ES keyframe sequence (Part 7, section 7.2).

The `getup_nn_mode` setting selects between them (`tars_ctrl.h`):

| Mode | Behaviour |
|---|---|
| 0 | keyframes only |
| 1 | network on the 1st and 3rd attempts, keyframes on the 2nd (the default set by the firmware glue) |
| 2 | network only |

A failed network attempt (timeout) is handled like a failed keyframe attempt. The firmware never runs the network without the glue that installs it (`getup_nn_fn` is `NULL` otherwise).

![Firmware data flow](imgs/rl_p8_firmware_flow.png)

*Figure 8.2: one 100 ms decision on the robot. The observation is built from the IMU (through the Mahony filter), the joint read-back or stored target, the clock, and the values the firmware kept from the last step. The network output then goes through the same clamp, scale, rounding, dead-band, and speed limit that the simulator uses (Part 3, section 3.7).*

### 8.5 Deployment gates

Deployment is a sequence of gates. A later gate is not tried until the earlier one passes.

![Deployment gates](imgs/rl_p8_gates.png)

*Figure 8.3: the five gates. G1 to G3 are passed for the nominal case of the final checkpoint (G3 in section 8.6). G4 and G5 need the robot.*

| Gate | What it checks | Status for `final_it500.pt` |
|---|---|---|
| G1 export | the header is generated from the checkpoint and matches the firmware copy (`cmp`) | done: identical |
| G2 parity | the C network matches the Python reference on the test vectors | done: max difference 4 × 10⁻⁷ |
| G3 in the loop | the network runs inside the firmware's controller in simulation (`rl/test_c_loop.py --getup_mode 2`) | **passed** for the nominal case: 12/12 from both starts (section 8.6) |
| G4 bench | the robot lifted off the floor; serial log; leg targets match simulation for the same command | not done; no robot here |
| G5 floor | short walks on a flat surface, tethered, with the stop criteria below | not done |

Do not skip G3. It is the only test that runs the network through the firmware's own controller logic (supervisor, timing, retries) rather than the standalone C network.

### 8.6 Gate G3, run: the network inside the firmware's controller

Gate G3 asks whether the C network works through the firmware's own controller logic: the supervisor, the timing, and the retries, not just the standalone C function that Part 8, section 8.3 tested. The test is `rl/test_c_loop.py`. It builds the firmware's controller (`firmware/sim_wrapper.c` with `tars_ctrl.c` and `tars_rl_core.c`) into a shared library and drives it with the MuJoCo simulator.

The flag `--getup_mode` selects who gets up, as described in Part 8, section 8.4. The flag was added for this gate; its default (0) keeps the old behaviour. The command:

```bash
python rl/test_c_loop.py getup data/getup_cma/back_tau1.0_rate8.0.npy --n 12 --getup_mode 2
```

Results on the plain simulator with randomisation on (no fitted servo model and no IMU lag, the `TarsEnv` defaults used in `rl/test_c_loop.py` lines 32 to 33), 12 episodes from each start, seeds 6000 to 6011. These numbers were re-run in this revision and match the table:

| Mode | Who gets up | Back start | Front start |
|---|---|---|---|
| 0 | keyframes only | 12/12, mean 11.2 s | 12/12, mean 10.8 s |
| 2 | network only | 12/12, mean 2.8 s | 12/12, mean 2.9 s |
| 1 | network on attempts 1 and 3 | 12/12, mean 2.8 s | 12/12, mean 2.9 s |

![Figure 8.4: the in-loop get-up results](imgs/rl_p8_g3.png)

*Figure 8.4: mean time to stand, in seconds, for keyframes (mode 0) and the network (modes 1 and 2), from the back and the front. Every episode succeeded in every mode. Each bar is the mean of 12 episodes. There are no error bars because the test prints only the mean.*

What the results show: the network runs correctly inside the firmware's controller in simulation, from both starts, and it stands up about four times faster than the keyframe sequence. Mode 1 gives the same times as mode 2. This suggests the network succeeded on the first attempt in every episode, so the fallback to keyframes was never used. The test did not log attempts separately, so this is an inference, not a measurement.

What the results do not show: random start poses, the stress conditions of Part 7, the timeout and retry paths under failure, and anything on the real robot. Gate G3 is therefore passed for the nominal case only. Gates G4 and G5 are unchanged.

Exercise: 12 successes in 12 episodes is not proof of 100 % reliability. Using the Wilson interval of Part 7, section 7.7, compute the lower 95 % bound for 12 out of 12, and say what sample size would be needed to show a lower bound of 95 %.

### 8.7 Stop criteria and rollback

Stop and fall back at once if any of these happens during G4 or G5:

- the robot falls more than once in a session, or falls in a way the get-up routine cannot recover;
- servos overheat, stall, or report torque or position errors;
- joint targets stay at a limit for more than a short time;
- the behaviour clearly differs from simulation for the same command.

**Rollback.** Keep the previous firmware, the one with the CMA-ES keyframes, built and ready to flash before G4. Rolling back means flashing that build, not editing the network header on the robot.

**Record.** For every flashed build, save the firmware commit, the checkpoint name, the header `cmp` result, the parity result, and the bench or floor log. Then a deployed policy can always be traced to its training run.

### 8.8 Exercises

1. Re-export the checkpoint into a new folder and run `cmp` against the firmware copy. Explain why the result should be identical.
2. Using 8.1, write `W1'` for one weight: suppose `W1[0, 0] = 0.5`, `σ_0 = 0.2`. What is `W1'[0, 0]`?
3. The largest folded weight in this checkpoint is about 4 600. Explain why folding can produce large weights, and why float32 is still accurate enough for the parity test.
4. The parity test passed, but 6.6 % of raw means lie outside [−1, 1]. What would you change in training to reduce that, and what would you check afterwards?

### 8.9 Checkpoint for Part 8

1. Why is the observation normalisation folded into the first layer rather than kept as a separate step on the robot?
2. What are the two header files, and which one does the parity test use?
3. Why must the parity reference be clipped the same way as the C output?
4. What does `getup_nn_mode = 1` do, and why does the firmware never run the network without the glue?
5. Which gate has not been passed yet, and why does it matter more than the export or parity tests?

</details>

<details open>
<summary> <b>Part 9: Training in the cloud (Hugging Face)</b></summary>

### 9.1 Is the cloud worth it for this project?

Probably not for one run, and possibly yes for many runs at once.

The 150-iteration run in Part 6 took 208 seconds on this PC, and a 500-iteration run with 4 workers of 8 environments took about 12 minutes on this PC, extrapolated from the 150-iteration timing (Part 6, section 6.9). The default setup has 8 workers of 32 environments, so it takes several times longer per iteration; that time was not measured. A single run is cheap to do locally. The cloud helps in two cases:

- **Sweeps.** Several seeds or several reward settings trained at the same time. Each job is independent, so ten jobs take about as long as one.
- **Freeing the PC.** A long run does not tie up your machine.

The cost of the cloud is small for CPU work. The pricing page (below) lists CPU jobs at $0.01 to $1.90 per hour. A 12-minute run on the 8-vCPU flavour costs under one cent of compute, so money is not the constraint. Time to set up the job is.

### 9.2 What the platform provides (checked against the official pages)

The facts in this section come from two pages on the Hugging Face documentation site, read for this document:

- Pricing: <https://huggingface.co/docs/hub/jobs-pricing>
- The Python library guide: <https://huggingface.co/docs/huggingface_hub/guides/jobs>

**CPU flavours** (price per hour):

| Flavour | vCPU | RAM | Storage | Price |
|---|---|---|---|---|
| CPU Basic | 2 | 16 GB | 50 GB | \$0.01 |
| CPU Upgrade | 8 | 32 GB | 50 GB | \$0.03 |
| CPU XL | 16 | 124 GB | 1000 GB | \$1.00 |
| CPU Performance | 32 | 256 GB | 1024 GB | \$1.90 |

The page also lists GPU flavours from \$0.40 per hour. The project does not need a GPU (the network is 20 611 parameters; Part 1), so this document does not use them.

**Billing.** Billed by the minute, and only while the job is Starting or Running. There is no charge during the build. A running job that starts to fail is suspended, and billing stops.

**Submitting a job.** The library function is `run_job()`. The guide lists these parameters: `image`, `command` (a list), `flavor` (for example `cpu-upgrade`), `env`, `secrets` (encrypted on the server), and `timeout`. It returns a `JobInfo` object with `.url` and `.id`. The default timeout is 30 minutes, so a long job needs a longer `timeout`, such as `"2h"`.

Two sources disagreed on price during the research. A third-party skills page listed $0.10 per hour for `cpu-basic`; the official page says $0.01. This document uses the official page. Check the current price before you run anything.

### 9.3 What the job must contain

A job runs one command in a container. The container must have Python, the pinned packages, and this repository. The repository has three decisions to make before the first job, and this document does not make them for you:

1. **How the code reaches the job.** Options are: clone the repository inside the command (this needs the code on a remote the job can reach; this work did not push anything, so check that the branch you want is on a remote); or upload a zip file to a Hugging Face repository and download it inside the command.
2. **Which container image.** An image with Python 3.11 is the natural choice, because the README asks for 3.11. Confirm that the MuJoCo wheels install in that image before a long job.
3. **Where the results go.** Section 9.4.

Keep the token out of the command text. The `secrets` parameter exists for this.

### 9.4 An example job (not run)

The code below shows the shape of a job. **It has not been run, and no job was launched for this document.** The parameter names are from the guide; check them against the version of `huggingface_hub` you install.

```python
import os
from huggingface_hub import run_job

job = run_job(
    image="python:3.11",                       # to be confirmed (section 9.3)
    command=["bash", "-lc",
             "git clone <repository-url> tars && cd tars/tars_rl && "
             "pip install -r requirements.txt && "
             "python rl/ppo_getup.py --iters 500 --workers 6 --envs_per_worker 8 "
             "--threads 1 --out /tmp/getup_c4 && echo done"],
    flavor="cpu-upgrade",                      # 8 vCPU, $0.03 per hour
    timeout="1h",                              # the default is 30 minutes
    secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
)
print(job.url)
```

Notes on the example:

- `--workers 6` leaves two of the 8 vCPUs free for the main process. That follows the rule in Part 6, section 6.9.
- `--threads 1` keeps PyTorch from using more CPUs than the workers leave.
- `--out /tmp/getup_c4` is temporary storage inside the container. The job ends when the command ends, so the results must be uploaded before then (section 9.5).
- The `git clone` line needs a repository URL. The project's repository name and branch are not given here.

### 9.5 Getting the results back

The run's files are `log.csv`, `last.pt`, `best.pt`, and the printed output (Part 6, section 6.5). Upload them to a Hugging Face model repository, at the end of the same command or in a second job. One way is the `huggingface_hub` upload function `upload_folder`. This is not tested here.

```python
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="/tmp/getup_c4", repo_id="<your-user>/tars-getup", repo_type="model")
```

`<your-user>` is your Hugging Face name. The token must come from the environment, never from the file. Do not put the token in a chat, a commit, or the model card.

### 9.6 Checks before you trust a cloud checkpoint

A cloud checkpoint is only a file until it passes these checks, in order:

1. **The code.** Record the repository commit the job cloned, and the package versions it installed. A run with different packages is not comparable with a local run.
2. **The settings.** Print the checkpoint's `args` (Part 1, section 1.9). The `env_kw` must match the command you meant to run, not the code's defaults.
3. **The curves.** Compare the job's `log.csv` with a local run of the same settings (Part 6, Figure 6.2 for the shape).
4. **The evaluation.** Run `rl/eval_getup.py` on your own PC on the downloaded checkpoint (Part 7). Only that result counts.
5. **The export.** If the checkpoint goes to the robot, run the export and `cmp` (Part 8) on your PC, not in the cloud.

### 9.7 Control the cost and the time

- **Set the timeout.** A job that runs past its timeout is stopped. Choose a timeout about twice the expected time, using section 9.1's estimate.
- **Save often.** `--save_every` (default 20) decides how much work a stopped job loses.
- **Stop when the criteria say so** (Part 6, section 6.8). A run that is not learning is still a cost.
- **Check the job status** at the URL that `run_job` returns. The pricing page says billing stops on a job that fails.

### 9.8 Exercises

1. Using section 9.1 and the 1.4 s per iteration measured in Part 6, estimate the wall-clock time and the cost of ten 500-iteration runs on CPU Upgrade, run in parallel. State every assumption.
2. The example job puts the token in `secrets`. Explain why writing it into `command` would be a mistake, even in a private repository.
3. Which two checks in section 9.6 would catch (a) a wrong `env_kw` and (b) a changed package version?

### 9.9 Checkpoint for Part 9

1. Why does a single training run gain little from the cloud on this project?
2. What is billed, and when does billing start and stop?
3. Which function submits a job, and what does it return?
4. Why must the checkpoint be evaluated on your own PC before it is trusted?
5. What is still unresolved before the first job can run?

</details>

<details open>
<summary> <b>Part 10: How the firmware is wired together</b></summary>

### 10.1 Why this part matters

Parts 1 to 9 described the policy. This part describes the machine that runs it: which chip, which sensor and servo pins, which firmware files, and which task calls which. A reader who wants to change the robot needs this map before touching code. The code is in `main/boards/tars/`.

### 10.2 The hardware, from `board_config.h`

Only pins named in `main/boards/tars/board_config.h` are shown. Everything else (power, battery, camera, speaker) is outside this file and is not drawn.

![TARS wiring](imgs/rl_p10_wiring.png)

*Figure 10.1: the pins the firmware defines. The IMU uses I2C on GPIO 14 (SDA) and GPIO 48 (SCL). The servo bus uses UART 2 on GPIO 46 (TX) and GPIO 38 (RX). The touch button is on GPIO 3 and is active-low.*

| Item | Setting in `board_config.h` | What it means |
|---|---|---|
| servo bus | `MOTOR_UART_TX_PIN` 46, `MOTOR_UART_RX_PIN` 38 | one serial line shared by the 3 SCS009 servos |
| IMU | `IMU_I2C_SDA` 14, `IMU_I2C_SCL` 48 | the QMI8658 accelerometer and gyroscope |
| touch button | `TOUCH_BUTTON_GPIO` 3, active-low, 10 s reset | a digital sensor, not the chip's capacitive touch peripheral |
| task periods | robot task 2 ms, motor receive 20 ms | how often each loop runs |
| display | 320 × 240, ST7789V2, mirror and swap flags | the landscape panel on the robot |

**Rule from the project's constitution:** change GPIO numbers only in this board's `board_config.h`. Other boards have their own file, and a shared change to pins breaks them.

### 10.3 The firmware tasks

The chip runs several FreeRTOS tasks. Two matter for the policy.

| Task | Core | Period | Created in | What it does |
|---|---|---|---|---|
| `robot_task` | 0 | 2 ms | `tars_board.cc` | calls `robot_control()`; runs the learned controller, so it has a 6 KB stack |
| `motor_rx_task` | 1 | 20 ms | `tars_board.cc` | reads servo feedback through `motor_rx()`; reads the IMU when the learning code does not own it |
| `imu_task` | 1 | 100 Hz | `tars_rl.cc` | reads the IMU with `imu_read_once()` for the learned controller |

The learned controller runs in `robot_task`. The network needs 20 352 multiply-adds per decision (28×128 + 128×128 + 128×3; the layer sizes are in Part 1, section 1.3). Its run time on the chip is not measured here.

### 10.4 The call chain

The diagram shows the calls checked in the source. Orange is the control loop. Green is the servo write.

![Firmware components](imgs/rl_p10_firmware_components.png)

*Figure 10.2: the firmware components. The top layer is ESP-IDF glue, the middle layer is the portable C runtime, the bottom layer is the common drivers.*

Reading the chain from the top:

1. `tars_board.cc` starts `robot_task`, which calls `robot_control()` in `robot.cc`.
2. `robot_action.cc` calls `tars_rl_update()` in `tars_rl.cc`. This is where the control loop lives.
3. `tars_rl_update()` calls `tars_ctrl_step()` in `tars_ctrl.c`. That is the get-up supervisor, which decides between keyframes and the network (Part 8, section 8.4).
4. The network is installed as a callback, `getup_nn_cb()`, which calls `tars_mlp_forward_static()` in `tars_rl_core.c`.
5. `write_servos()` in `tars_rl.cc` calls `WritePos()` in `motor.cc` (line 113), which sends the servo targets through the servo protocol in `boards/common/motors/`.

Two dependencies are not in the figure, since the figure shows calls only: `imu_task` calls `imu_read_once()` in the common IMU driver, and `motor_rx_task` calls `motor_rx()` in `motor.cc`.

*Code as it stands at commit f883830 (these files have no uncommitted changes). Lines may move; comments marked `# box:` are added here.*

> **Code box 10.4: one decision, IMU to servo** (`main/boards/tars/tars_rl.cc` line 441; `tars_ctrl.c` lines 474 to 483; abridged)
>
> ```c
> void tars_rl_update(float vx_counts, float vyaw_counts)           /* tars_rl.cc:441 */
> {
>     /* box: runs at up to 500 Hz; the lines below copy the latest IMU estimate under a lock */
>     memcpy(up, s_up, sizeof(up));
>     memcpy(gyro, s_gyro, sizeof(gyro));
>     if (imu_age_us > 100000) {                          /* box: IMU stale for 100 ms: hold the nominal pose */
>         write_servos(zero, 0.0f);
>         return;
>     }
>     tars_ctrl_step(&s_ctrl, up, gyro, dt, vx_counts, vyaw_counts, q, &z);   /* box: supervisor, gait, network */
>     write_servos(q, z);                                 /* box: send the targets to the servos */
> }
>
> /* inside tars_ctrl_step, the get-up network branch (tars_ctrl.c:474 to 483) */
> if (c->nn_acc >= 0.1f) {                                /* box: one decision every 100 ms */
>     nn_frame_(c, up, gyro, frame);
>     obs[0] = fminf(c->t_state / 10.0f, 1.5f);           /* the time slot, as in Part 2 */
>     memcpy(&obs[4], frame, sizeof(frame));              /* the current frame, slots 4 to 15 */
>     memcpy(&obs[16], c->nn_have_pf ? c->nn_pf : frame, sizeof(frame));   /* the previous frame, slots 16 to 27 */
>     c->getup_nn_fn(c->getup_nn_ctx, obs, act);          /* -> getup_nn_cb -> tars_mlp_forward_static */
>     c->nn_acc -= 0.1f;
> }
> ```
>
> **In plain words.** The control loop ticks every 2 ms (500 Hz), but the network runs only once per 100 ms decision, so each decision is held for about 50 ticks. Between decisions the rate limits in Part 3 move the targets smoothly. Servo commands leave this code only through `write_servos`.

### 10.5 Why the C runtime is separate

`tars_rl_core.h` states that it has no ESP-IDF dependency. The network code, the Mahony attitude filter, and the policy state live there. That means the same C file compiles on a PC. The parity check in Part 8, section 8.3, uses exactly this: it compiles `tars_rl_core.c` with a C compiler, with no ESP-IDF at all.

This is the most useful design fact for a student. You can test the control logic on a laptop in seconds, and you only need the chip for the parts that touch hardware (UART, I2C, timers, tasks).

### 10.6 Build, flash, and calibrate the robot

The root `README.md` describes the steps. This section gives the order and the checks, and names the commands that the README gives. Nothing in this section has been run on a robot for this document.

**1. Build the firmware.** The build uses ESP-IDF version 5.5.3, which must be activated in the shell first. The README gives the command for each region (China and Global), using the profiles in `configs/`:

```bash
mkdir -p build/package-configs
idf.py -B "build/packages/tars-$region" -DSDKCONFIG="$profile" -DIDF_TARGET=esp32s3 build
```

Each build directory contains `rig-tars.bin`, `board_assets.bin`, and the flash arguments. Flash the application and assets from the same build.

**2. Flash.** Two routes, from the README. The easy one is the official web flasher (`https://tools.xgorobot.com/`) in desktop Chrome or Edge: connect the robot with a USB data cable, select RIG-TARS, and follow the prompts. The offline route uses the package for your region. Use `idf.py monitor` or the serial tools in `tools/tars_log/` to read the device's output.

**3. Calibrate.** Power the robot. Follow the on-screen animation to stand TARS upright and align both legs. Tap the top touch key to save the servo zero positions and the IMU alignment together. The README describes this tap as the step that saves the servo zero positions.

**4. Reset if needed.** Hold the top touch key through the 10-second countdown to clear Wi-Fi and calibration data. Releasing early cancels the reset.

**Rules before the first flash on a robot.** These come from Part 8, section 8.5 and 8.7:

- Keep the previous working firmware on disk before you flash anything new.
- Do not flash a network build that has not passed gates G1 to G3.
- Record the firmware commit and the checkpoint name with every flash.
- The servo bus and the IMU must work before any leg moves. Check the serial output first (`tools/tars_log/`).

Exercise: the calibration step stores the servo zeros. If you move the robot's legs by hand after calibration, what happens to the zeros, and what would you check before you trust the next get-up test?

### 10.7 Servo IDs, directions, and the joint mapping

The policy outputs three numbers. The firmware turns them into three servo position commands, one per servo, in the servo's own *counts*. This section is the translation table between the two. Its source is `main/boards/tars/tars_rl.cc`, lines 1–10 (the mapping note), 64–69 (constants), 328–338 (`compute_pos`), and `motor.cc` lines 113–119 (`WritePos`).

**Which servo is which.** The firmware's mapping note records the mapping confirmed on the real robot:

| Motor index in firmware | Joint in the simulator | What a positive count means |
|---|---|---|
| 0 (servo ID 1) | `hip_l`, the left arm | the foot moves forward |
| 1 (servo ID 2) | `hip_r`, the right arm | the foot moves backward |
| 2 | `lift` | legs retract upward, for a negative `lift_mm` |

The third servo's ID is not written in the code the document reads. The mapping is by motor index. Hip directions are stored as constants `kHipDir = {+1, -1}`. The code comment calls this "hypothesis (a)", which means the signs were set from the real robot's behaviour, not derived from a drawing.

**From an angle to counts.** The conversion for a hip is

$$\text{count} = \text{sign} \times \text{dir} \times \frac{\theta}{k_{\text{count}}}, \qquad k_{\text{count}} = \frac{300}{1024}\ \text{degrees} = 0.0051133\ \text{rad per count}$$

where $\theta$ is the joint angle the policy asked for (clamped to ±2.4 rad), `dir` is +1 or −1 from the table above, and `sign` is a per-servo setting stored on the robot. The lift is converted differently: the command in metres is multiplied by 1000 to millimetres, and then `tars_lift_offset` (`robot_action.cc` line 62) turns the lift height into a count offset using the crank-and-slider geometry. The lift is clamped to ±14 mm, the same as in training (Part 3, section 3.2).

**Stored settings.** Three settings are kept in the robot's storage (NVS), and they are the only things that differ from unit to unit:

| Setting | Meaning | Set by |
|---|---|---|
| `s0`, `s1`, `s2` | the sign of each servo: `+` or `-` | `tars_rl_set_mapping3` (`tars_rl.cc` line 581) |
| `swap` | `1` if servo ID 2 is the left arm | `tars_rl_set_mapping`, with `swap_lr` |
| `flip` | an older single sign, read only if the per-servo keys are missing | older firmware |

Two other paths set the same values: the MCP tool `self.tars.learned_mapping` and the `map` command of the serial log tool (`tools/tars_log/`). The firmware logs the mapping at start-up when a sign is negative or the sides are swapped (line 193).

**Limits.** Every servo command is clamped to ±520 counts (`kMaxCounts`, line 70). That is about ±2.66 rad, larger than the policy's ±2.4 rad limit, so it is a safety margin and not part of the policy.

**Why this matters for the policy.** A wrong sign or a swapped side does not produce an error. The robot still moves, but the left leg does what the policy asked of the right one. The symptom is a get-up that fails, or a stand that tilts to one side. Check the mapping before you trust any test on the robot: the log tool's `map` command shows the stored values. The developer tool `self.tars.learned_selftest` gives a direction check with the robot held in the air: step 1 should move both feet forward by about 20°, and step 2 should retract the legs by about 12 mm. If a foot moves the wrong way, the sign or the side is wrong.

Exercise: the policy's action on `hip_r` is +0.5, which is +1.2 rad. Assume `s0 = +` and `s1 = -`. (a) With `swap` off, what count does servo ID 2 receive? (b) With `swap` set to 1, which servo receives the count, and what value? Use the conversion above; the answer is about +235 counts.

### 10.8 Calibration: what is stored, in what order, and how to check it

Calibration gives the robot two references: where each servo's zero is, and which way the IMU is mounted. Both are needed before the learned controller can run. The sequence below comes from `FinishCalibration()` in `main/boards/tars/robot.cc` (lines 152–177), which runs when the calibration is confirmed (the top-key tap in the root README).

**Two ways to calibrate the IMU.** The first is the upright path above, run by the touch-key calibration. The second is the developer tool `self.tars.learned_calibrate_imu`, which records two still poses: step 0 with the robot upright, and step 1 with the robot tilted forward by about 30°. The header comment in `tars_rl.cc` names both paths. The tool's description gives the two steps and says the result is saved after both; the algorithm that combines the two poses was not read for this section.

**The order matters.** `FinishCalibration` does two things, in this order:

1. **IMU reference first.** `tars_rl_calibrate_imu_upright()` samples the IMU while the robot stands still and upright. It computes a 3 × 3 rotation matrix from the accelerometer frame to the robot frame, and it estimates the gyroscope's zero-rate offset from the same still period. The matrix is saved to NVS as nine values scaled by 10⁴ (keys `r0` to `r8`), with a flag `cal = 1` (`save_calibration`, `tars_rl.cc` lines 205–230).
2. **Servo zero positions second.** `WriteZeroPos()` reads the feedback position of each servo. Every servo must report a position between 100 and 900 counts. If one does not, the routine stops and shows `SERVO n NOT DETECTED` on the display. Otherwise the three positions are written to flash at address `0xFFF000` (a 4 KB region is erased first).

The reason for the order: if the servo write fails, the device is left in calibration, but the IMU reference is already saved and does not need to be redone.

**What is stored, and where:**

| Item | Storage | Keys or address | Read at boot by |
|---|---|---|---|
| IMU rotation matrix | NVS, namespace `tars_rl` | `r0`–`r8`, `cal` | `load_calibration()`, `tars_rl.cc` line 194 |
| gyro zero-rate offset | RAM, estimated while the robot is still (comment at `tars_rl.cc` line 122) | none | not stored in NVS |
| servo zero positions | flash | `0xFFF000`, three 32-bit values | `ReadZeroPos()`, `robot.cc` line 104 |
| sign and swap of servos | NVS | `s0`–`s2`, `swap` | `load_calibration()` (Section 10.7) |

If the zero read from flash fails, `ReadZeroPos()` falls back to a built-in default of `{430, 540, 492}` counts (`robot.cc` line 25). That default is a fallback for a robot that has never been calibrated. It is not a calibration, and a robot on the default zeros is not safe to test.

**Boot checks.** After a reset, the serial output shows the stored values. Use `idf.py monitor` or the tool in `tools/tars_log/` and look for these lines:

| Log line | Meaning | Action if it is wrong |
|---|---|---|
| `zeropos [0]: ...`, `[1]`, `[2]` | the three stored zero positions | a value outside 100–900 means the read failed; calibrate again |
| `IMU calibration loaded from NVS` | the rotation matrix was read | if missing, run calibration again |
| `IMU calibration missing` (warning) | no matrix stored | calibrate; the robot will not autostart |
| `servo mapping loaded from NVS: ...` (warning) | a sign or swap is set (Section 10.7) | check the mapping before any test |

**When to calibrate again.** Calibrate after any of these: the servos or horns are removed or re-seated; the IMU board is moved or replaced; the robot is reassembled; The code does not say what a small zero error does on the floor, but it is a servo offset the policy does not know about. A wrong IMU matrix means the attitude the firmware computes is not the attitude of the body, and the supervisor's decisions depend on that attitude.

**Check the attitude.** Stand the robot upright and still, then read the serial output. The firmware's up vector (Part 2, section 2.8) should be close to the value the simulator gives for an upright body, which is the vertical axis (Part 2, section 2.3). A large error while the body is level points at the IMU matrix or the gyro offset.

Exercise: suppose the boot log shows `zeropos [1]: 40` and the servo 2 is physically fine. Why would the robot not be safe to test, and which step of the calibration would you repeat?

### 10.9 The firmware states: what the supervisor does, and when it changes

The supervisor (`tars_ctrl.c`, called from `tars_rl_update`) is a state machine. Every control step it reads the body's up vector, the gyroscope, and the time in the current state, and it either stays or moves to another state. The fifteen states are in the enum `tars_state_t` (`tars_ctrl.h` lines 57–66).

**The states.**

| State | What the robot does | How it is left |
|---|---|---|
| `STAND` | holds the standing pose; a walk or turn command starts a gait | a tilt of more than 60° lasting 0.3 s goes to `FALLEN`; a command goes to a gait |
| `WALK_F`, `WALK_B` | walks forward or backward with the gait tables (Part 11, section 11.1) | the command stops, or a fall goes to `FALLEN` |
| `TURN_L`, `TURN_R` | turns in place with the turn gait | as for walking |
| `FALLEN` | relaxes toward the nominal pose and waits until still | when still for 0.6 s, the next state is chosen (below) |
| `GETUP1` | plays the keyframes over 7 s (the firmware's own get-up) | upright (up vector's vertical part above 0.97) and gyro norm below 0.6 rad/s for 0.5 s goes to `GETUP2A`; still not up after 8 s, the robot relaxes and goes to `FALLEN` once still |
| `GETUP_NN` | the learned network acts every 0.1 s | upright (above 0.96), gyro norm below 0.9 rad/s and the arms near nominal for 0.5 s goes to `STAND`; no stand within 7 s goes to `FALLEN` |
| `GETUP2A`, `GETUP2B`, `GETUP2C` | the three finishing stages: they bring the lift and the hips to the standing pose | when the lift and hips reach the standing pose, the robot goes to `STAND` |
| `FAILED` | no more get-up attempts | entered after `max_attempts` (3) failed attempts |
| `RECOVER` | escapes from side-lying or upside-down onto the front or back | then `GETUP_NN` |
| `MOTION` | plays a show motion from a table (`tars_motions.h`) | the motion ends, or the body tilts past its limit for 0.2 s |
| `ROLL` | rolls by IMU feedback (a frontflip, a backflip, a pinwheel) | the roll completes |

![Supervisor states](imgs/rl_p10_states.png)

*Figure 10.3: the get-up supervisor. Boxes are states, arrows are the rules from the table above. The thresholds are the defaults in `tars_ctrl.c` and `tars_ctrl.h`. The motion and roll states are left out of the diagram.*

The motion and roll states are outside the get-up pipeline; they are listed so that a state name in a log is not a surprise.

**The fall and get-up rules, with their numbers.** These are the defaults set in `tars_ctrl.c` (lines 45–65) and the comments in `tars_ctrl.h`:

| Rule | Value | Where |
|---|---|---|
| "fallen" means the up vector's vertical part is below 0.5 (a tilt above 60°) | `fall_up_thresh` = 0.5 | `tars_ctrl.h` |
| the tilt must last this long before `FALLEN` | `fall_time` = 0.3 s | `tars_ctrl.h` |
| "still" means the gyroscope norm is below 0.3 | in `FALLEN` (`tars_ctrl.c` line 400) | `tars_ctrl.c` |
| still this long before a get-up starts | `still_time` = 0.6 s | `tars_ctrl.h` |
| attempts before `FAILED` | `max_attempts` = 3 | `tars_ctrl.c` line 45 |
| time before a network attempt is given up | `nn_timeout` = 7.0 s | `tars_ctrl.c` line 65 |

**Which get-up runs.** In `FALLEN`, once the robot is still, the supervisor first checks for side-lying and upside-down. If neither applies, it chooses the get-up using `getup_nn_mode` (Part 8, section 8.4). The rule is `use_nn = mode 2, or mode 1 and attempts is even`. Each attempt increments `attempts`. So with mode 1, the first attempt uses the network (attempts = 0), the second uses the keyframes (attempts = 1), and the third uses the network again (attempts = 2). This is the "1st and 3rd" in Part 8.

**Why the robot waits.** Every attempt starts only after the robot has been still for 0.6 s. The network also needs a clean start: its first commands are taken from the relaxed pose (`nn_q` and `nn_a`, set at `tars_ctrl.c` lines 426–430). Starting while the robot is still rolling would give the network an observation that it never saw in training.

**The counter that resets.** A successful escape from side-lying or upside-down sets `attempts` back to 0 (lines 419–420), so the next get-up gets a full set of attempts.

Exercise: a robot lies on its back and mode is 1. The first network attempt times out after 7 s without standing. Which state comes next, which get-up runs on the following attempt, and what is `attempts` at that point? (Hint: `attempts` was incremented when the first attempt began.)

*Code as it stands at commit f883830 (these files have no uncommitted changes). Lines may move; comments marked `# box:` are added here.*

> **Code box 10.9: the supervisor's fall test and get-up choice** (`main/boards/tars/tars_ctrl.c`, lines 273 to 278, 401 to 424 and 774; abridged)
>
> ```c
> /* fall test, in every state except the get-up, recovery, roll and show motions */
> if (up[2] < c->fall_up_thresh) c->fall_t += dt; else c->fall_t = 0.0f;   /* box: fall_up_thresh = 0.5 */
> if (c->fall_t >= c->fall_time) { c->state = TARS_S_FALLEN; ... }        /* box: 0.3 s of tilt over 60 degrees */
>
> /* FALLEN: relax, then choose how to get up once still */
> if (c->still_t >= c->still_time) {
>     if (up[2] > 0.5f) {
>         c->state = TARS_S_STAND;                        /* box: already upright: stand */
>     } else if (c->attempts >= c->max_attempts) {
>         c->state = TARS_S_FAILED;
>     } else if (fabsf(up[1]) > 0.8f || up[2] < -0.5f) {
>         c->state = TARS_S_RECOVER;                      /* box: side-lying or upside-down: escape first */
>         c->attempts++;
>     } else {
>         const int use_nn = c->getup_nn_fn && (c->getup_nn_mode == 2 ||
>                            (c->getup_nn_mode == 1 && (c->attempts % 2) == 0));
>         c->state = use_nn ? TARS_S_GETUP_NN : TARS_S_GETUP1;   /* box: the network or the keyframes */
>     }
> }
>
> /* the keyframe stages end in STAND (tars_ctrl.c:774) */
> if (fabsf(c->zc) < 0.0003f) { c->state = TARS_S_STAND; ... }
> ```
>
> **In plain words.** The fall test needs the body to stay over 60° from upright for 0.3 s, so a brief wobble does not count. Once the robot is still, the supervisor chooses: stand if already upright, stop after the attempts run out, escape first if on its side or upside-down, and otherwise use the network or the keyframes, depending on the mode. Each attempt uses a counter, so mode 1 alternates between network and keyframes.

### 10.10 Operating modes, stored settings, and the developer tools

The learned behaviours do not run all the time. The robot has a few switches, each stored in the robot's settings (NVS, namespace `tars_rl`), and a set of developer tools that change them. This section lists the switches, their defaults, and the safe order for using them. The code is in `tars_rl.cc` (lines 88–141 for the defaults, 232–250 and 408–420 for the switches, 252–262 for autostart).

**The stored settings.**

| NVS key | Meaning | Default when the key is missing | Values |
|---|---|---|---|
| `auto` | autostart at power-up | 2 | 0 off; 1 stand and get up, walking commands ignored; 2 stand, get up, and accept walking commands |
| `gait` | gait set (walking tables) | 6 (the set called "v9") | index into the gait sets |
| `getup` | get-up mode | 1 | 0 keyframes only; 1 network on attempts 1 and 3; 2 network only (Part 8, section 8.4) |
| `cal`, `r0`–`r8` | IMU calibration | none | Section 10.8 |
| `s0`–`s2`, `swap` | servo signs and sides | none | Section 10.7 |

**The learned mode.** The learned mode is the state in which the supervisor runs: fall detection, get-up, and (depending on the setting) walking. It is switched on and off by `tars_rl_set_mode(enable, dry_run)`, and it has two flags:

- `enable`: the mode is on or off. Turning it off resets the supervisor and returns the robot to its nominal pose.
- `dry_run`: the supervisor computes its commands and logs them, but does not move the servos. The log line says `DRY RUN: servos not driven`.

The mode refuses to turn on until the IMU calibration exists. The log then says `refusing to enable: IMU axis calibration missing`. A manual switch also cancels autostart for the rest of that power-up, so a manual choice is never overwritten.

**Autostart.** If `auto` is 1 or 2, the learned mode starts by itself about 4 seconds after power-up, but only if the calibration is stored and the calibration mode is off (`tars_rl.cc` lines 252–262). It starts once per power-up. Autostart is the setting most likely to surprise someone with the robot on the bench: a robot that was calibrated and powered on will try to stand by itself.

**The developer tools.** The firmware exposes MCP tools (Model Context Protocol, a standard way for an AI assistant to call functions on a device) under the names below. They are registered in `main/boards/tars/tars_board.cc`. Their descriptions are written for developers, and the learned-mode tool says so.

| Tool | What it does |
|---|---|
| `self.tars.learned_mode` | turn the learned mode on or off, with `enable` and `dry_run` |
| `self.tars.learned_calibrate_imu` | the IMU axis calibration in two steps: step 0 upright and still, step 1 tilted forward about 30° and still; it saves when both are done (Section 10.8) |
| `self.tars.learned_mapping` | set the servo signs and sides (Section 10.7) |
| `self.tars.learned_status` | report the state machine, the attitude, and the servo targets |
| `self.tars.learned_selftest` | a servo direction check with the robot held in the air: step 1 moves both feet forward about 20°, step 2 retracts the legs about 12 mm, step 3 resets, 0 relaxes |
| `self.tars.calibrate` | the zero calibration: mode 1 starts it (robot upright, legs aligned, still); mode 0 confirms the zeros and the first IMU calibration; the learned mode then starts if the setting allows |
| `self.tars.servo_enable`, `self.tars.servo_disable` | torque on or off for all servos; disable stops walking, show motions, balance, and self-recovery, and keeps the zeros and the IMU calibration |
| `self.tars.forward`, `self.tars.turn`, `self.tars.motion` | a walk, a turn, or a show motion |
| `self.tars.set_personality` | sets the honesty and humour parameters (0 to 100) of the robot's personality; not related to the servos or the learned behaviour |

**The safe order on the bench.** This order follows the tool's own warning, which says to try `dry_run=1` first while holding the robot:

1. Calibrate the IMU and the servo zeros (Section 10.8), with the robot upright and still.
2. Check the mapping with the log tool (Section 10.7).
3. Turn the learned mode on with `dry_run=1`, holding the robot in your hands. Read the commands in the log: they must be small and must match what you expect for a level robot.
4. Only then turn the learned mode on with `dry_run=0`, with the robot on a tether or a stand, and one hand ready to switch it off (`learned_mode` with `enable=0`, or `servo_disable`).
5. Keep the previous firmware ready to flash (Part 8, section 8.7).

**What to avoid.** Do not leave autostart on while the robot is being handled, and do not call the learned-mode tool with `dry_run=0` before the dry run has been read. The tool description itself says not to call it unless the user asks.

Exercise: the robot is calibrated, `auto` is 2, and the robot is powered on with the learned mode never switched manually. What is the first thing the robot does 4 seconds after power-up, and what would stop it from doing that?

![Operating modes](imgs/rl_p10_modes_flow.png)

*Figure 10.4: how the learned mode is switched on. Autostart runs about 4 s after power-up, only if the stored `auto` setting is 1 or 2 and both calibrations exist (`tars_rl.cc` lines 189–262). A manual switch in the same power-up cancels autostart.*

### 10.11 The keyframe finishing stages and the side-lying escape

Two parts of the get-up are not learned, and they are not shown elsewhere in this document: the three finishing stages after a keyframe stand-up, and the escape from side-lying or upside-down. Both are in `main/boards/tars/tars_ctrl.c`.

**The finishing stages (`GETUP2A`, `GETUP2B`, `GETUP2C`).** The keyframe sequence (`GETUP1`) ends with the robot upright, but still with its legs and arms near the keyframe pose. The three stages bring it to the standing pose in a fixed order. Each stage slews: a command moves toward a target at a limited speed, one control step at a time.

| Stage | Target | Speed limit | Leaves when |
|---|---|---|---|
| `GETUP2A` | lift to `lift_up` (13 mm) | 0.05 m/s | the lift is within 0.5 mm of `lift_up` |
| `GETUP2B` | hips to 0 (arms down to vertical); lift held at `lift_up` | 1.2 rad/s on the hips (`hip_rate_down`) | the hips are within 0.02 rad of 0 |
| `GETUP2C` | lift to 0 (legs extended); hips held at 0 | 0.012 m/s on the lift, 1.2 rad/s on the hips | the lift is within 0.3 mm of 0, then `STAND` |

The order is the point. The legs retract first, so the arms can come down without dragging the body. The arms come to vertical before the legs extend, so the feet do not meet the floor while the arms are still out. The lift extends slowly at the end. The defaults are set in `tars_ctrl.c` lines 43–44 (`lift_up` and `hip_rate_down`).

**The network path does not use these stages.** `GETUP_NN` goes straight to `STAND` when it succeeds (Section 10.9). The network was trained to finish the stand-up itself.

**Side-lying escape.** `RECOVER` is entered when the body is on its side (`|up[1]| > 0.8`, `tars_ctrl.c` line 406). The escape plays eight keyframes over 2.4 s. They are stored in the firmware as `kSideQu`, `kSideQl` and `kSideZ` (lines 224–226): one arm pushes on the floor while the other rolls the body. The escape is over when the body is nearly level from the side (`|up[1]| < 0.40`) for 0.15 s. The escape then resets the attempts counter (Section 10.9), so the robot gets a full set of attempts from the front or back.

**Upside-down escape.** When the robot is upside down (`up[2] < -0.5`, `tars_ctrl.c` line 408), it uses a three-part motion over 1.35 s:

1. the arms lift away from the floor at −14 mm, hips at 0 (0 to 0.30 s);
2. both hips swing to +2.2 rad, to tip the body (0.30 to 0.65 s);
3. both hips swing to −2.2 rad, to roll it onto its front or back (0.65 to 1.00 s), then everything returns to zero.

The escape is over when the body is clear of the floor (`up[2] > −0.35` with `|up[0]| > 0.65`, or `up[2] > 0.5`) for 0.15 s.

**Why the escapes matter.** The get-up assumes the robot starts from its front or back. From side-lying or upside-down, the attempts would otherwise be spent on a posture the get-up cannot start from.

Exercise: the robot is upside down, and the second part of the escape is running at t = 0.5 s. What are the hip targets at that moment? If the body is clear of the floor from t = 0.9 s onward, at what time does the escape end?

![Escape curves](imgs/rl_p10_escape_curves.png)

*Figure 10.5: left, the side-lying escape. The eight keyframes are interpolated linearly over 2.4 s, for the two hips and the lift (values from `tars_ctrl.c` lines 224–226). Right, the upside-down escape: a fixed three-phase sequence over 1.35 s (`tars_ctrl.c` lines 561–567).*

### 10.12 The network's input on the robot, slot by slot

Part 2 describes the 28-number observation as seen in training. This section shows how the firmware builds the same vector on the robot, and where the two differ.

The firmware function `nn_frame_` (`tars_ctrl.c` lines 242–249) builds one 12-number frame. The network's input is two frames: the current one and the one captured 20 ms earlier. The table matches each firmware value to the training value in Part 2, section 2.2.

| Firmware value | Formula in `tars_ctrl.c` | Training value | Same? |
|---|---|---|---|
| `frame[0..2]` | `−up` | `−up` (the IMU, lagged in the calibrated plant) | yes |
| `frame[3..5]` | `gyro × 0.25` | `gyro × 0.25` | yes |
| `frame[6]`, `frame[7]` | the hip positions after the rate limit (`nn_q`) divided by 2.4 | the applied hip target divided by the hip scale | yes |
| `frame[8]` | the lift position (`nn_q`) divided by 0.014 | the applied lift target divided by the lift scale | yes |
| `frame[9..11]` | a copy of `frame[6..8]` | `a_prev`: the applied normalised action from the previous base step | **no** (see below) |
| observation slot 0 | `min(t / 10, 1.5)` | `min(t / 10, 1.5)` (`sim/getup_env.py` `_obs`) | yes |
| observation slots 1–3 | zero | zero, because the get-up has no walking command | yes |
| previous frame | the frame captured 20 ms before the decision (`nn_pf`) | the previous base step's frame | yes |

**The difference in slots 9–11.** In training, these slots hold `a_prev`, the applied action kept from the previous base step. On the robot, the firmware copies the current hip and lift positions into them, so they repeat slots 6–8 rather than showing the previous step. The size of the effect on the get-up has not been measured. The change would be to store the previous applied command in the firmware, which is a code change this document does not make.

**The rates match.** The firmware's `nn_hip_rate` is 8 rad/s and `nn_lift_rate` is 0.25 m/s (`tars_ctrl.c` lines 66–67). These equal the training environment's `rate_hip=8.0` and `rate_lift=0.25` (`sim/tars_env.py` line 25), so a commanded change of the same size takes the same time in simulation and on the robot.

**The timing matches.** The network acts every 0.1 s (`nn_acc >= 0.1`), the same decision rate as training. The earlier frame is captured at 0.08 s, so the two frames are 20 ms apart, as in training.

Exercise: at a decision, the hip's applied position is 0.8 rad, and at the previous base step it was 0.7 rad. Using the 2.4 rad scale, compute `frame[6]`, `frame[9]`, and what training's slot 9 holds. What is the difference in slot 9, in normalised units?

![Frame slot map](imgs/rl_p10_slot_map.png)

*Figure 10.6: the 12 numbers of one frame, in training and on the robot. In training, slots 9–11 hold the previous action. The firmware copies the rate-limited hip and lift instead (Section 10.12).*

### 10.13 Thresholds: what "up" and "still" mean on the robot

The simulator and the firmware decide that a get-up has succeeded with different tests. The table lists them side by side. The simulator's tests are in `sim/getup_env.py` (lines 116 and 141). The firmware's are in `tars_ctrl.c` (lines 448, 493 and 494).

| Test | Simulator (training and evaluation) | Firmware, learned get-up (`GETUP_NN`) | Firmware, keyframe get-up (`GETUP1`) |
|---|---|---|---|
| upright | up vector's vertical part above 0.97 | above 0.96 | above 0.97 |
| still | gyro norm below 0.6 rad/s | below 0.9 rad/s | below 0.6 rad/s |
| arms nominal | hips within 0.35 rad, lift within 0.012 m | hips within 0.35 rad, lift within 0.012 m | not tested |
| height | body height above 0.066 m | not tested | not tested |
| hold time | 1 s of stability before success (`stand_time > 1.0`, `_reward_v2`) | 0.5 s | 0.5 s |

**What this means for the policy.** The firmware's upright and still tests are looser for the learned get-up than the simulator's, so a stand the robot counts as a success is not always one the simulator would count. The arm test is the same in both. The height test exists only in the simulator. The gap matters only when the robot is near the boundary, which is where a get-up often ends.

**The still test for starting a get-up.** Before any attempt, the robot must be still: the gyro norm below 0.3 rad/s for 0.6 s (`tars_ctrl.c` line 400; Section 10.9). This threshold is not in the simulator. It is the firmware's own rule for "the robot has settled".

**The gyro offset.** The firmware comments say the real IMUs have a zero-rate offset of 0.1 to 0.17 rad/s (`tars_rl.cc` line 122), while the training assumed 0.012 rad/s. The firmware estimates the offset while the robot is still and subtracts it in the IMU task before the filter (`tars_rl.cc` line 302). An uncorrected offset of 0.17 rad/s would be more than half of the 0.3 rad/s still threshold.

**What is not traced.** This section did not follow every input to the still test back to the IMU task, so it is not confirmed that the still test always sees the corrected gyro values. This is the first thing to check if a robot never starts a get-up after falling.

Exercise: the robot is still, but its gyro reads 0.2 rad/s with no offset correction. Does the still test pass? If the true offset is 0.15 rad/s and is subtracted, what is the reading, and does the test pass? Which threshold decides, and which value does it use?

![Thresholds](imgs/rl_p10_thresholds.png)

*Figure 10.7: the upright and still thresholds for the simulator and the firmware. Both firmware tests must hold for 0.5 s; the simulator's success test holds for 1 s (Section 10.13).*

### 10.14 Diagnosing a failed get-up, and what this document does not show

When a get-up fails on the robot, four sources tell you why: the live status, the learned-mode history, the saved error records, and the servo replies. The commands are in the repository's own serial tool.

**The live status and the servos.** `tools/tars_log/tars_serial.py` has these commands (from `tools/tars_log/README.md`):

| Command | What it shows | When to use it |
|---|---|---|
| `scan` | whether servos 1, 2, and 3 reply, and the bus voltage | first, before anything moves |
| `status` | the firmware's current state | during a failed get-up |
| `watch --seconds 5` | the attitude, servo feedback, and voltage in real time | to see the posture during an attempt |
| `errors` | the saved error records | after the attempt |

A `NO REPLY` from a servo in `scan` means a wiring, power, or ID fault, and no get-up can succeed until it is fixed.

**The learned-mode history.** The firmware keeps up to 160 learned-mode events in RAM (`tars_rl.cc` line 154). They are lost at power-off. The shell command `learn log` prints them. Each entry has a kind number (`hist_push` in `tars_rl.cc` lines 159–170):

| Kind | Event |
|---|---|
| 0 | a supervisor state change, with the previous and new states, the attitude, and the attempt number (`tars_rl.cc` line 472) |
| 1 | the learned mode was turned on; the `to` field is 1 for a dry run (line 246) |
| 2 | the learned mode was turned off (line 246) |
| 3 | autostart turned the learned mode on (line 259) |
| 4 | the reason for the last restart (power-on, brownout, or other) (line 366) |
| 5 | a show motion was requested (line 774) |
| 6 | a show motion ended (line 486) |

Read the state changes in order. A get-up that goes `FALLEN`, `GETUP_NN`, `FALLEN`, `GETUP_NN`, `FAILED` used all of its attempts. A get-up that goes `FALLEN` and never reaches `GETUP_NN` never found the robot still, or it found a side-lying posture and went to `RECOVER`.

**The saved errors.** The error log keeps up to 10 records in the NVS partition named `errors` (`tars_error_log.cc` line 23 for the capacity, and lines 191–193 for the partition). They survive power-off, so they show failures the RAM history does not. The `errors` command reads them.

**Reading the attitude.** The attitude in each history entry is the up vector, stored in units of 0.01 (`tars_rl.cc` `hist_push`). A level robot has about (0, 0, 100). Compare the entry at `FAILED` with the entry at the start of the attempt to see which way the robot was tilted.

**What this document does not show.**

- **Real get-up results.** The repository and this document contain no record of a get-up on the robot. The simulated results (Part 7) and the in-loop results (Part 8, section 8.6) are the only evidence. Gate G4, the sim-to-robot comparison in Part 8, has not been run.
- **The `tau1.0` in the keyframe file name.** This is now explained in Part 11, section 11.1: it is the torque scale used when the keyframes were searched.
- **The effect of the firmware's differences on the success rate.** Section 10.13 lists the threshold differences, but their effect on the success rate has not been measured.
- **The slot 9–11 difference.** Section 10.12 identifies it. Its size is not measured.

Exercise: the history shows `FALLEN`, `GETUP_NN`, `FALLEN`, `GETUP1`, `FALLEN`, `GETUP1`, `FAILED`. Which get-up ran on each attempt? How many attempts were made, and what does the `getup` setting (Section 10.10) tell you about the expected order?

### 10.15 Exercises

1. From `board_config.h`, find the robot task period. Using the policy's 10 Hz decision rate (Part 3), how many robot-task loops run per decision?
2. Using the call chain, write the path from the IMU to a servo write, naming each function. Which step is the only one that touches hardware directly?
3. Why must `tars_rl_core.c` avoid ESP-IDF headers? Name one test that becomes possible because of it.
4. A teammate changes `TOUCH_BUTTON_GPIO` in `boards/arm/board_config.h` to make the Tars button work. What is wrong with this change, citing the rule in 10.2?

### 10.16 Checkpoint for Part 10

1. Which two pins carry the servo bus, and which two carry the IMU?
2. On which core does `robot_task` run, and why does its stack need to be larger than the others?
3. Which function calls the network, and through which callback?
4. Why does the portable C runtime not depend on ESP-IDF, and what does that allow?
5. Which servo index drives the left hip, and what does `swap` change?
6. What are the two calibration steps stored on the robot, and where is each one kept?
7. From `FALLEN`, which get-up runs on the first attempt when `getup` is 1, and why?
8. Which developer tool turns the learned mode on, and what must you do before using `dry_run=0`?
9. After `GETUP1` sees the robot upright and still for 0.5 s, which state comes next, and what are the three stages that follow it?
10. From side-lying, how many keyframes does the escape play, and what ends it?
11. Which frame slots does the firmware fill with copies of slots 6–8, and what does training put in those slots?
12. Which still-test threshold is the firmware's own rule, and which one is the simulator's upright threshold?
13. Where are the saved error records kept, and which history kind records a dry-run start?

</details>

<details open>
<summary> <b>Part 11: Data files, and the searches that made them</b></summary>

The simulator and the firmware use a few small data files. They are the bridge between the learned pieces and the hand-designed pieces: the keyframes that the get-up falls back to, the gait parameters for walking, and the generated headers the firmware compiles. This part explains their formats and where they come from.

### 11.1 The file formats

**Equation 11.1: the walking gait.** A gait is a periodic pattern for the hips and the lift. The firmware evaluates it at phase $\varphi = 2\pi f t$ (`tars_ctrl.c` lines 109–110):

$$q(t) = q_0 + a_1\cos\varphi + b_1\sin\varphi + a_2\cos 2\varphi + b_2\sin 2\varphi, \qquad z(t) = z_0 + c_1\cos\varphi + d_1\sin\varphi + c_2\cos 2\varphi + d_2\sin 2\varphi$$

The ten numbers and the frequency $f$ are the fields of `tars_gait_t` (`tars_ctrl.h` lines 27–33). Worked number: for the forward v9 gait, $f = 1.512\,\text{Hz}$, so one cycle lasts $1/f = 661$ ms, and at $t = 0$ the hip target is $q_0 + a_1 = 0.04046 - 0.03238 = 0.00808$ rad. Figure 11.1 draws these curves.

**What the keyframe file name means.** `back_tau1.0_rate8.0.npy` records the two settings the search used (`rl/getup_cma.py` line 103). `tau1.0` is the torque scale: the search multiplies the actuator force range by it when an episode is not randomised (lines 39 and 40). `rate8.0` is the hip rate limit the search used, in rad/s. No script parses the name. Several scripts hard-code this exact file name instead (for example `rl/bc_getup.py` line 25 and `rl/eval_getup_c.py` line 28), so renaming the file breaks them, and the name is the only record of the settings.

**Keyframes (`data/getup_cma/*.npy`).** A NumPy array of 28 numbers. The first 14 are hip keyframes and the last 14 are lift keyframes, each in the range −1 to +1. The C code multiplies them by the ranges in the get-up structure: a hip value of 1.0 means 2.4 rad, and a lift value of 1.0 means 0.014 m. The keyframes are spread evenly over 7.0 seconds (`tend`), and the code linearly interpolates between them (`interp_` in `tars_ctrl.c`). The file name also contains `tau1.0`; the code does not read the name, so the meaning of `tau` in the name is not confirmed here.

The file is loaded like this, and the C controller receives the same numbers through `sim_set_getup` (`sim/c_in_loop.py`):

```python
import numpy as np
x = np.load("data/getup_cma/back_tau1.0_rate8.0.npy")   # shape (28,)
hip_keyframes, lift_keyframes = x[:14], x[14:]
```

Exercise: the interpolation position is `t / tend × (k − 1)`. At t = 3.5 s, with k = 14 and tend = 7.0 s, which two keyframes does the controller use, and what weight does each get?

**Gait parameters (`data/walk_cma_cal/*.json`).** A JSON file with one key, `params`, holding 15 numbers. The names are `q0, a1, b1, a2, b2` (hip), `z0, c1, d1, c2, d2` (lift), `f` (frequency in Hz), and four feedback gains `kp_h, kd_h, kp_z, kd_z`. The firmware's struct `tars_gait_t` (`tars_ctrl.h` lines 27–33) holds the same fifteen numbers in the same order. The gait is a sinusoid with two harmonics. With phase φ = 2π·f·t, `gait_eval_` in `tars_ctrl.c` computes

$$q_{\text{hip}} = q_0 + a_1\cos\varphi + b_1\sin\varphi + a_2\cos 2\varphi + b_2\sin 2\varphi$$

and the lift has the same form with `z0, c1, d1, c2, d2`. Two feedback terms are added: `kp × θ + kd × ω`, where θ is the torso's pitch (from the up vector) and ω is the pitch rate from the gyroscope. The feedback corrects the torso's pitch while walking.

**Generated headers (`main/boards/tars/tars_gait_params_v*.h`).** The header files are written by `firmware/gen_params_set.py`, and each carries the warning `DO NOT EDIT`. Each header holds one `static const tars_gait_t` per gait (forward, backward, turn). The values are the JSON values written as C literals; for the forward v9 gait, `q0 = 0.04045756` matches the JSON's `q0 = 0.0404575634`.

**Provenance.** Each generated header has a comment that names its source, for example `runs/walk_cma_cal/fwd_s5.json`. The `runs/` folder is git-ignored, so that path does not exist in the repository. The tracked copy is in `data/walk_cma_cal/`, and the values match. The generator `firmware/gen_params_set.py` and the generated headers were left unchanged while this document was written. A reader who regenerates a header from the `data/` copy will still see the `runs/` path in the comment, because the generator writes it. Fixing that is a separate decision; this document only records it.

**Where each file lives:**

| Folder | Content | Tracked by git |
|---|---|---|
| `data/getup_cma/` | get-up keyframes (`.npy`, 28 numbers) | yes |
| `data/walk_cma/` | an earlier forward gait (`fwd_v4.npy`) | yes |
| `data/walk_cma_cal/` | calibrated gait parameters (`.json`) | yes |
| `main/boards/tars/tars_gait_params_v*.h` | generated firmware gait tables | yes |
| `runs/` | your own outputs | no (ignored) |

Exercise: a gait file has `f = 1.512`. How long is one gait cycle, in seconds? And if the controller runs the gait at 500 Hz, how many control steps are in one cycle?

![Forward gait cycle](imgs/rl_p11_gait_cycle.png)

*Figure 11.1: the forward v9 gait over one cycle. The curves come from the Fourier terms in `tars_gait_params_v9.h`, which the firmware evaluates at `tars_ctrl.c` lines 109–110. At 1.512 Hz one cycle takes 661 ms. The gyro feedback is added on top and is not drawn.*

### 11.2 The CMA-ES searches that found the keyframes and gaits

CMA-ES (covariance matrix adaptation evolution strategy) is a search method that needs no gradient. Each generation it draws a population of candidate parameter vectors from a Gaussian, scores each one by running it in the simulator, and moves the Gaussian toward the better candidates. Its only inputs are the scores, so it works on a simulator whose internals cannot be differentiated. The price is many simulator runs: the searches here evaluate thousands of episodes.

The library is `cma` (version 4.5.0, pinned in `requirements.txt`). Four scripts use it. Each one writes its results under `runs/`, which git ignores; the results that the firmware uses are copied into `data/` (Part 11, section 11.1).

| Script | Searches for | Simulator | Score for one candidate |
|---|---|---|---|
| `rl/getup_cma.py` | 28 keyframe numbers, open loop | nominal physics | success: 800 + 20 × (time left before `tend`); failure: the return |
| `rl/getup_cma_cal.py` | the same 28 numbers, starting from the flashed keyframes | calibrated (Part 3, section 3.8) | the same rule, with a smaller step size |
| `rl/walk_cma.py` | the 15 gait parameters | randomised | mean over episodes: a fall costs a penalty, progress is capped, drift and stillness are penalised |
| `rl/walk_cma_cal.py` | the same 15 gait parameters | calibrated | as above, plus a penalty for shaking (energy above 5 Hz in the hip command) and for servo effort |

**Equation 11.2: the get-up score** (`rl/getup_cma.py` line 55). A rollout scores

$$S = \begin{cases} 800 + 20\,(t_{\text{end}} - t_{\text{succ}}) & \text{if the robot stands and stays up} \\ \text{return} & \text{otherwise} \end{cases}$$

with $t_{\text{end}} = 7$ s. A successful rollout always scores above 800, and a faster stand scores higher. Worked number: a stand at $t_{\text{succ}} = 2.3$ s scores $800 + 20 \times 4.7 = 894$. A candidate's score is the mean of its four rollouts, one nominal and three randomised (Figure 11.2).

**The get-up score, step by step** (`rollout` in `rl/getup_cma.py`, lines 35–56). A candidate is a list of 28 numbers. The rollout turns them into a hip and lift trajectory. The hip command is rate-limited to `rate` rad/s (8 rad/s by default), and the lift to 0.25 m/s. The rollout runs the trajectory in the simulator and records whether TARS reaches the upright, still pose. A success scores 800 plus 20 for each second before the end of the window. A failure scores only its return, which is a small number. So any successful candidate beats any failed one, and among successes the faster one wins.

**Randomisation.** Each candidate is run once on the nominal physics and again on `ndr` randomised episodes (3 by default; 6 in the calibrated refinement). The candidate's score is the mean over those episodes. It counts as a success only if it succeeds in every one (`all(...)` in the optimiser loop). This rule is what keeps a keyframe from working only on the exact simulator it was found in.

**The gait score.** `rl/walk_cma.py` scores a gait by the mean over episodes of a per-episode value. A fall gets a penalty that is larger for an early fall. Progress is clipped to a cap, and drift sideways and standing still are penalised. `rl/walk_cma_cal.py` adds two terms: a penalty on high-frequency shaking, and a penalty on servo effort. These terms keep the gait from winning with a fast jitter that the calibrated servo cannot follow.

**Rerunning a search.** The commands below are the ones in the scripts' own headers, with their flags checked against the code. They need the `cma` package and several minutes to hours of CPU time, depending on the population.

```bash
python rl/getup_cma.py back --gens 80 --pop 32
python rl/getup_cma_cal.py back --gens 60 --pop 32 --procs 9 --tag _c1 --sigma 0.12
python rl/walk_cma_cal.py fwd --gens 60 --pop 28 --procs 9 --tag _c1 --x0 data/walk_cma/fwd_v4.npy --sigma 0.15
```

The `--tag` flag adds a suffix to the output file name, so a new search does not overwrite an old one. The `--x0` flag starts the search from a given file. `--sigma` sets the initial step size: a smaller value searches near the starting point.

**Two cautions.** First, a search optimises whatever the simulator rewards. If the simulator is wrong in some way, the search can find a solution that exploits the error. The randomisation and the calibrated refinement are the defences; the robot tests (Part 8, section 8.5, gates G4 and G5) are the final check. Second, CMA-ES finds a good point, not the best one. Two runs with different seeds or start points can find different gaits, and the firmware's choice is a judgement, not a proof of optimality.

Exercise: a candidate succeeds at 3.0 s of a 7.0 s window. What is its score? Another candidate fails with return 12.5. Which one does CMA-ES prefer, and why does the score rule make the failure's exact return almost irrelevant?

**Equation 11.3: the CMA-ES mean update.** Each generation samples $\lambda$ candidates around a mean $m$ with spread $\sigma$ (and a learned shape matrix $C$), ranks them by score, and moves the mean toward the best $\mu$:

$$x_k = m + \sigma\, \mathcal{N}(0, C), \qquad m' = \sum_{i=1}^{\mu} w_i\, x_{i:\lambda}$$

where $x_{i:\lambda}$ is the $i$-th best candidate and $w_i$ are recombination weights that decrease with rank, so better candidates pull harder. The spread $\sigma$ and the shape $C$ also adapt each generation. The code uses `--pop 32` candidates per generation and passes the negated scores to the optimiser, which minimises. This is the standard CMA-ES update, implemented by the `cma` package.

![CMA-ES generation](imgs/rl_p11_cma_loop.png)

*Figure 11.2: one generation of the CMA-ES search in `rl/getup_cma.py`. A candidate's score is the mean of its four rollouts (lines 90–94). A success scores 800 + 20 × (tend − tsucc) (line 55). The best point is saved under `runs/getup_cma/`.*

### 11.3 The walking search, step by step

Section 11.2 explained the search method. This section explains what the walking search scores, because the score decides which gait the robot is given. The code is `rl/walk_cma_cal.py`.

**What one candidate is.** A candidate is a set of 15 gait numbers (the search variables). Each candidate is run in the calibrated simulator for several random seeds, and the results are averaged into one score. The default number of seeds is 20 (`--nseeds`, line 128).

**The score (`objective`, from line 92).** Each run gives a distance walked, a lateral drift, a fall flag and some roughness measures. The score is built from these pieces:

| Piece | Value in the file | What it does |
|---|---|---|
| time reference | `T_REF = 15.0` s (line 87) | the run length used to scale the distance |
| distance cap | `CAP = 0.30` m per 10 s | progress above this earns no extra reward |
| fall penalty | `FALL_PEN = 0.8`, reduced for runs that lasted longer | a fall costs score |
| fall credit | `FALL_CREDIT = 0.4`, scaled by speed | a fall after walking earns part of the credit, so the search has a gradient |
| stillness | `STILL_PEN = 0.25`, applied when the progress is below 15% of the cap | stops the search from settling on a gait that does not walk |
| lateral drift | `0.3 × lateral / (T_REF / 10)` | sideways drift costs score |
| roughness | three penalties: high-frequency shaking (`W_HF = 0.15`), effort (`W_EFF = 0.30`), and body shaking (`W_SMOOTH = 0.0`, so off by default) | the weights are at lines 26 to 28 |

**Why the score has these pieces.** A score that only counted distance would reward a fast fall. A score that only penalised falls would reward standing still. The fall credit and the stillness penalty are there to push the search between these two.

**Turning.** The same file has a turning mode (`MODE == 'turn'`). Its cap is `--turn_cap`, default 0.45 (line 141), which the file describes as 3.6 rad per 10 s at full reward.

**From the search to the robot.** The gait numbers are written to JSON (`data/walk_cma_cal/*.json`), and `firmware/gen_params_set.py` turns them into a C header (Section 11.1). The firmware evaluates them with the formula in Section 11.1, and the gait set is chosen with the `gait` setting (Section 10.10). The default set is 6, named "v9, sinusoid hips" (`tars_rl.cc` line 88).

**A worked number.** A run that walks 0.3 m in 15 s, without falling, has `dxn = 0.3 / (15 / 10) = 0.2`. That is below the cap of 0.30, so the distance term is 0.2. The stillness test is `dxn < 0.15 × 0.30 = 0.045`, which is false, so no stillness penalty applies.

Exercise: a run falls at 6 s after walking 0.12 m. Compute the fall penalty with `FALL_PEN × (1 − 0.5 × surv / T_REF)`, where `surv` is 6, and the distance term. Is the score for this run above or below the score for the 0.3 m run with no fall, and what decides it?

### 11.4 Checkpoint for Part 11

1. Which two folders hold the tracked data, and which folder holds the ignored outputs?
2. What are the 28 numbers in a keyframe file, and how are they scaled?
3. Name the three parts of a gait's formula that the firmware evaluates.
4. In the get-up score, why does a success always beat a failure?
5. Why does the search rule require success in every randomised episode, not only on average?
6. What does a generated header's source comment point to, and why does that matter for a reader who wants to regenerate it?
7. What does the fall penalty depend on, and why does the score include a fall credit as well as a penalty?

</details>

<details open>
<summary> <b>Part 12: Closing: the code tour and where to go next</b></summary>

This part ties the parts together. It follows the code path from the training command to the robot, names the file that owns each step, and lists what the document does not cover. Read it after Parts 1 to 8, or as a map before you change anything.

### 12.1 The training path

![Figure 12.1: the code path from training to the robot](imgs/rl_p11_code_map.png)

*Figure 12.1: the code path from training to the robot. Blue: training code. Green: evaluation. Orange: firmware and deployment. Arrows show the main calls in the order they happen.*

The training command starts `rl/ppo_getup.py`. It imports the simulator through `sim/` and the calibration through `calib/`, so the scripts add those folders to the import path. The main files, in the order a step passes through them:

| File | Role | Key names |
|---|---|---|
| `rl/ppo_getup.py` | the PPO loop: rollouts, advantages, updates, logs, checkpoints | command-line options, `log.csv` writer |
| `rl/ppo.py` | the network and the input normaliser | `ActorCritic`, `RunningNorm`, `mlp` |
| `sim/vec_env.py` | the parallel simulator: worker processes each holding several environments | `VecTars` |
| `sim/getup_env.py` | the get-up task: the reward (`_reward_v2`), the speed limits, the success test, the IMU clipping | `GetupEnv`, `STRESS` is in `rl/eval_getup.py` |
| `sim/tars_env.py` | the simulator core: the servo model, the sensors, the MuJoCo step, the 28-number observation | `TarsEnv`, `_frame`, `_obs`, `step` |
| `calib/eval_cal.py` | the calibrated plant (`calibrated_kwargs`, Part 3, section 3.8) | `calibrated_kwargs` |
| `model/tars.xml` | the MuJoCo robot model | bodies, joints, actuators |

When you read the code, follow one decision: `VecTars` asks each `GetupEnv` for a step; `GetupEnv` turns the policy's action into a rate-limited target and asks `TarsEnv` to advance the physics; `TarsEnv` returns the observation; `GetupEnv` computes the reward from the state.

### 12.2 The evaluation path

Two evaluators check a checkpoint, and they should agree:

- `rl/eval_getup.py` runs the policy in Python, on fixed seeds, against the firmware's keyframes. It also defines the stress conditions (`STRESS`).
- `rl/eval_getup_c.py` runs the C controller, through `sim/c_in_loop.py`, which loads `firmware/sim_wrapper.c` as a shared library. `rl/test_c_loop.py` is the in-loop test used for gate G3 (Part 8, section 8.6).

If the two evaluators disagree, the C controller is the one that matters for the robot, and the difference must be found before the checkpoint is exported.

### 12.3 The deployment path

The export (`rl/export_getup_c.py`) reads the checkpoint, folds the input normalisation into the first layer (`fold` in `rl/export_c.py`, Part 8, section 8.1), and writes `tars_rl_getup_nn_weights.h`. That header is copied into the firmware tree, `main/boards/tars/`. On the robot:

| File | Role |
|---|---|
| `main/boards/tars/tars_rl_core.c` | `tars_mlp_forward`: the network arithmetic, with the input clamp and the output clamp (Part 8, section 8.3) |
| `main/boards/tars/tars_ctrl.c` | `tars_ctrl_step`: the get-up supervisor, which decides between keyframes and the network |
| `main/boards/tars/tars_rl.cc` | `getup_nn_cb`: connects the network to the supervisor; `tars_rl_update` runs the control loop |
| `main/boards/tars/tars_board.cc` | creates the FreeRTOS tasks (`robot_task` on core 0, `motor_rx_task` on core 1) |

Part 10 gives the wiring and the task map. Part 8 gives the checks that must pass before a build goes to the robot.

### 12.4 Common changes, and where they go

The project's rules (`CLAUDE.md` at the repository root) apply to every change. The most relevant for this document:

| If you want to change | Edit | Also do |
|---|---|---|
| the reward | `_reward_v2` in `sim/getup_env.py` | retrain, then evaluate (Part 7); the old checkpoint's reward is in its `args` |
| a stress condition | the `STRESS` dictionary in `rl/eval_getup.py` | say whether the condition lies inside the training range (Part 7, section 7.6) |
| a servo pin | `main/boards/tars/board_config.h` only | rule 3 of `CLAUDE.md`: GPIO numbers change only in the board's own `board_config.h` |
| the network | retrain, export, parity test, copy the header | repeat gates G1 to G3 (Part 8, section 8.5) before flashing |
| shared driver code (`main/boards/common/`) | the shared file | rule 2 of `CLAUDE.md`: check every board, or put the change behind a board condition |
| board-specific behaviour | the board's own folder | rule 1 of `CLAUDE.md`: one board per change |

Do not commit a change to the firmware and to `rl/` in the same commit unless they are the same feature. Keep each commit to one board and one purpose.

### 12.5 What this document does not cover

- **Walking.** The walking gait is found by a CMA-ES search (`rl/walk_cma_cal.py`) and played by the firmware. Only the viewer is described ([`view_walk.md`](view_walk.md)).
- **Hardware results.** No robot was available for this document. Gates G4 and G5 are not passed (Part 8, section 8.5).
- **Cloud runs.** Part 9 describes the platform and the steps. No job was launched.
- **Voice, display, Bluetooth, camera, and power.** These are in the firmware but are outside the learning pipeline. Part 10, section 10.10 lists the developer tools that control the learned behaviour, and nothing more.
- **The C controller's walking and turning code,** beyond the calls in Part 10.

### 12.6 Where to go next

1. Run Part 0's three checks on your machine.
2. Run Part 1's one-episode exercise, then Part 6's smoke test.
3. Make one change on purpose, such as a smaller reward weight, and compare the curves with the baseline (Part 6, section 6.9 for the time budget).
4. Read the evaluation's failure cases (Part 7, section 7.8) before you trust any new checkpoint.

### 12.7 Reproducibility: what is recorded, and what is not

Two runs of the same command do not have to match. Four things decide whether a result can be repeated: the random seeds, the package versions, the code version, and the files produced.

**The seeds that are set.** `rl/ppo_getup.py` sets the PyTorch and NumPy seeds from `--seed` (default 0; lines 36, 37 and 210). The CMA-ES searches each set their own seed: `rl/getup_cma.py` uses seed 1 (line 78) and `rl/walk_cma_cal.py` uses seed 3 (line 178). The walking search takes its number of seeds from `--nseeds`, default 20 (`rl/walk_cma_cal.py` line 128).

**The package versions that are pinned.** `tars_rl/requirements.txt` pins `mujoco==3.17.0`, `numpy==2.4.6` and `torch==2.14.1`. The Python version is not pinned (Section 0.9).

**What is not recorded.**

- **The code version.** The search found no code that writes the git commit into a run's output. A run folder therefore does not say which code produced it.
- **The file hashes.** The search of `rl`, `sim`, `calib` and `firmware` found no SHA-256 or MD5 hash of a checkpoint, a keyframe file or a gait file.
- **The run folders are not tracked.** `/runs/` is in `tars_rl/.gitignore`, so the outputs that the document refers to are only on the machine that made them.

**What to do.** For each result you keep, write a short run note with the following. The git commit is `git rev-parse HEAD` in the repository root. The Python version is from `python -V`. The file hashes are from `sha256sum` on each checkpoint and keyframe file. The command you ran is the full line, with all its flags. Keep the note next to the result, in a folder that is tracked or backed up.

**Limits of this check.** This section did not test whether two runs on the same machine produce identical numbers with these seeds, and it did not test a second machine. Those two checks would settle the question.

Exercise: write the run note for one of the commands in Section 7.4. List each line you would record, and say which of them this repository already records and which you would have to add.

### 12.8 Git: what to commit, and what to leave out

This section is about the repository state at the time of writing. Check it again with `git status` before you commit anything, because the state will have changed.

**What is ignored (from `tars_rl/.gitignore` and the root `.gitignore`).** The folders `/.venv/`, `/.build/`, `/runs/`, `/media/`, `/firmware/generated/` and `.ruff_cache` are ignored. The ignore rules do not mention `build-config.sh`, and this checkout has no such file at the repository root. If the file appears, check its status before committing: it may hold local settings.

**What is not tracked yet.** The new document `tars_rl/doc/rl_walkthrough.md` is untracked, and so are most of the figures in `tars_rl/doc/imgs/`. Only two images in that folder are tracked. If the document is committed, the figures it refers to must be committed with it, or the links will break on another machine.

**Changed code that is not part of the document.** `tars_rl/rl/eval_getup.py` (a comment change) and `tars_rl/rl/test_c_loop.py` (a new `--getup_mode` flag) are modified and not committed. They are separate from the document and should be committed in their own commit.

**The notes file.** The working notes are kept outside the repository and should not be committed.

**The commit message.** A commit message written with Claude's help ends with the co-author line `Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>`.

Exercise: run `git status --short` and sort every line into one of three groups: commit with the document, commit separately, or leave out. Give the reason for each.

### 12.9 Checkpoint for Part 12

1. Which file starts the training, and which file defines the reward?
2. What does `rl/test_c_loop.py` test that `rl/eval_getup.py` does not?
3. Which file folds the normalisation into the first layer, and which function on the robot runs the network?
4. Which board file holds a servo pin, and why must no other board's file change in the same change?
5. Name two things this document does not cover.
6. Name the four things that decide whether a result can be repeated, and say which of them the repository records.
7. Which folders are ignored by git, and what should you check before committing `build-config.sh`?

</details>

<details open>
<summary> <b>Appendix A: Glossary</b></summary>

| Term | Meaning | Where it appears |
|---|---|---|
| action | the three numbers the policy outputs, in [-1, 1] | Part 3 |
| advantage | how much better an action was than the critic expected | Part 5, section 5.3 |
| attitude | the robot's orientation in space, estimated from the IMU | Part 2, section 2.8 |
| actor | the network that outputs the action | Part 1, section 1.5 |
| checkpoint | a saved file with network weights and settings (`.pt`) | Part 1, section 1.9 |
| clipping | limiting a value to a range | Part 5, section 5.4 |
| critic | the network that estimates the value of a state (training only) | Part 1, section 1.5 |
| CMA-ES | a black-box search method used to find gaits and keyframes | Part 11, section 11.2 |
| dead-band | a range of commands with no effect on the servo | Part 3, section 3.3 |
| decision | one policy step, every 100 ms (five base steps) | Part 1, section 1.4 |
| discount factor γ | the weight on each later reward, 0.995 per decision | Part 4, section 4.10 |
| environment | the simulated robot and task that the policy acts in | Part 1, section 1.5 |
| episode | one attempt from a start pose until success or time-out | Part 0, section 0.3 |
| export | converting the trained network into C arrays for the firmware | Part 8, section 8.1 |
| firmware | the program on the robot's chip | Part 10 |
| GAE | generalised advantage estimation, a way to average future advantages | Part 5, section 5.3 |
| gate | a check that a build must pass before the next step | Part 8, section 8.5 |
| IMU | the inertial sensor: accelerometer and gyroscope | Part 2, section 2.6 |
| keyframe | a stored pose the firmware moves through to get up | Part 0, section 0.2 |
| MJCF | the XML format that describes a MuJoCo model | Part 0, section 0.5 |
| MuJoCo | the physics engine used for the simulator | Part 0, section 0.5 |
| observation | the 28 numbers the policy is given | Part 2 |
| parity | agreement between two implementations on the same inputs | Part 8, section 8.3 |
| PPO | proximal policy optimisation, the learning algorithm used here | Part 5 |
| plant | the simulated robot, including its servo model | Part 3, section 3.8 |
| policy | the function from observation to action | Part 0, section 0.3 |
| potential | the state value used to shape the reward | Part 4, section 4.3 |
| return | the discounted sum of rewards | Part 4, section 4.10 |
| reward | the per-decision number the policy learns to increase | Part 4 |
| rollout | the data collected from the simulator before one update | Part 5, section 5.2 |
| servo | a motor with a built-in position controller | Part 0, section 0.1 |
| stress test | an evaluation under conditions outside the nominal set | Part 7, section 7.2 |
| tanh | the function that squashes values into [-1, 1] | Part 0, section 0.4 |
| gait | the 15-parameter walking pattern (sinusoid with two harmonics plus feedback) | Part 11, section 11.1 |
| dry run | the learned mode computes its commands but does not drive the servos | Part 10, section 10.10 |
| MCP tool | a function the firmware exposes to an AI assistant or a developer tool | Part 10, section 10.10 |
| NVS | the chip's key-value storage, used for the calibration and the settings | Part 10, section 10.8 |
| supervisor | the firmware's state machine that decides between walking, standing, falling, and getting up | Part 10, section 10.9 |
| up vector | the body's up direction, written in body coordinates | Part 2, section 2.8 |
| zero position | the servo count that corresponds to the calibrated stance | Part 10, section 10.8 |
| warm start | starting training from a saved checkpoint | Part 6, section 6.7 |
| KL divergence | a measure of how far the new policy moved from the old one in one update; the learning-rate rule watches it | Part 5, section 5.6 |
| entropy | how spread out the policy is; the entropy bonus stops it collapsing too early | Part 5, section 5.5 |
| epoch | one full pass over the data collected in a rollout | Part 5, section 5.7 |
| minibatch | a slice of the data used for one gradient step | Part 5, section 5.7 |
| horizon | the number of decisions each environment collects before an update | Part 5, section 5.7 |
| learning rate | the step size of the optimiser; here it adapts to the KL divergence | Part 5, section 5.6 |
| probability ratio | the new policy's probability of an action divided by the old one's | Part 5, section 5.4 |
| log_std | the learned logarithm of the policy's spread, one value per joint | Part 3, section 3.2 |
| Gaussian (normal) distribution | the bell-shaped distribution the action is sampled from | Part 3, section 3.2 |
| running normaliser | running mean and variance that centre and scale the inputs | Part 2, section 2.5 |
| privileged state | simulator-only values the critic sees and the actor does not | Part 1, section 1.3 |
| domain randomisation | varying the simulator's physics each episode, so the policy does not depend on one setting | Part 3, section 3.5 |
| truncation | an episode cut off by the time limit, not by a real end | Part 5, section 5.2 |
| bootstrapping | estimating the value after a cut-off with the critic | Part 5, section 5.2 |
| servo count | the smallest position step of a servo: 300/1024 degrees | Part 3, section 3.3 |
| rate limit | the largest change an output may make in one step | Part 3, section 3.4 |
| Mahony filter | the firmware's attitude filter, which fuses the gyro and accelerometer | Part 2, section 2.8 |
| generation | one round of sampling and updating in CMA-ES | Part 11, section 11.2 |
| Fourier pattern | a periodic signal written as a sum of cosines and sines | Part 11, section 11.1 |
| weight and bias | the numbers a network learns: the matrix entries (weights) and the offsets (biases) | Part 0, section 0.10 |
| gradient | the slope of the score with respect to each weight; it says which way to move the weight | Part 0, section 0.10 |
| log-probability | the logarithm of a probability density; used because it stays a usable number | Part 0, section 0.10 |

</details>


<details>
<summary> <b>Appendix B: Answers to the calculation exercises</b></summary>

Only the exercises with a single numerical or yes/no answer are listed. The open questions (run notes, `git status` sorting, cloud planning, the reasons a sim-to-robot gap matters) have no single answer, and they are not repeated here. Each answer was computed from the formulas in the document; the scratch script used is not in the repository.

**Part 3, section 3.9 (worked in the text).** Target 1.20 rad, which is 68.8°, which is 234.7 counts. The servo is told 235 counts (68.9°). A jump from −0.5 to +0.5 at 0.067 per base step needs 15 base steps (0.3 s).

**Part 4, section 4.10 (discounted return).** Rewards: 0.5 at decisions 0 to 26, and 30 at decision 27. With γ = 0.995 the return is **38.86**, because the discount over 27 decisions is 0.873. With γ = 0.9 the return is **6.45**, because the discount over 27 decisions is 0.058, so the late success bonus is worth almost nothing.

**Part 5, section 5.9.** At λ = 0.99 the GAE horizon is 1/(1 − 0.99) = **100 decisions**. It is noisier because the estimate uses more future rewards, and each one carries its own variance.

**Part 5, section 5.10.** Already worked in the text: ratio 1.22, clipped term 1.2, and a learning rate of 1.0 × 10⁻⁴.

**Part 6, section 6.9.** The 150-iteration run took 208.3 s, which is **1.39 s per iteration** with 4 workers × 8 environments. For 800 iterations with the same settings, that is about **18.5 minutes**. This assumes the time per iteration stays constant.

**Part 7, section 7.10 (Wilson interval).** For 12 out of 12 the 95 % lower bound is **0.758** (the upper bound is 1.0). For 10/12 the interval is 0.552 to 0.953. To show a lower bound of at least 0.95 with every episode a success, you need **73 episodes** in a row.

**Part 8, section 8.8, item 2.** W₁′[0, 0] = 0.5 / 0.2 = **2.5**.

**Part 10, section 10.7 (servo counts with swap).** With `swap` off, the right-hip command goes to motor index 1 (servo ID 2), and the sign product s₁ × kHipDir[1] is (−)(−) = +. Servo ID 2 receives **+235** counts. With `swap` set to 1, the right-hip command goes to motor index 0 (servo ID 1), and the sign product s₀ × kHipDir[0] is (+)(+) = +. Servo ID 1 receives **+235** counts. The count is the same; only the servo that gets it changes.

**Part 10, section 10.9 (mode 1, network then timeout).** The network attempt times out, so the state becomes **FALLEN**. The attempt counter is 1 before the second attempt starts, so the check `attempts % 2 == 0` is false, and the second attempt runs **GETUP1 (keyframes)**. The counter is **2** after that attempt starts.

**Part 10, section 10.11 (upside-down escape).** At t = 0.5 s the second phase (0.30 to 0.65 s) is running, so both hips are at **+2.2 rad**, and the arms stay at −14 mm. If the body is clear from t = 0.9 s, the clear test (0.15 s) passes at **t = 1.05 s**, and the escape ends there, before its 1.35 s timeout.

**Part 10, section 10.12.** Frame slot 6 = 0.8 / 2.4 = **0.333**. Frame slot 9 on the robot = 0.333, a copy of slot 6. Training slot 9 holds the previous action, 0.7 / 2.4 = **0.292**. The difference is **0.042** in normalised units.

**Part 10, section 10.13.** A gyro reading of 0.2 rad/s is below the 0.3 rad/s still threshold, so the test **passes** without correction. If the 0.15 rad/s offset is subtracted, the reading is 0.05 rad/s, which also passes. The threshold that decides for a get-up is the **0.3 rad/s** rule in `FALLEN` (`tars_ctrl.c` line 400).

**Part 10, section 10.14 (history).** The history shows GETUP_NN on attempt 1, then GETUP1 on attempts 2 and 3. Mode 1 expects **GETUP_NN on attempt 3**, so the history does not match mode 1 as set. Two explanations fit: the `getup` setting was changed between attempts, or a side-lying escape reset the counter. Check the `getup` value and the escape entries in the history before drawing a conclusion.

**Part 0, section 0.10 (hidden value).** $\tanh(-0.5 \cdot 2 + 0.5) = \tanh(-0.5) = -0.462$. With the weight set to 0, the input to $\tanh$ is $0.5$ and the hidden value becomes $\tanh(0.5) = 0.462$: the sign flips, because the weight was the only thing making the input negative.

**Part 11, section 11.1 (keyframe interpolation).** At t = 3.5 s, position = 3.5 / 7.0 × 13 = 6.5. The controller uses **keyframes 6 and 7** (counting from 0), each with weight **0.5**.

**Part 11, section 11.1 (gait cycle).** One cycle is 1 / 1.512 = **0.661 s**. At 500 Hz that is about **331 control steps**.

**Part 11, section 11.2 (get-up score).** A stand at 3.0 s of a 7.0 s window scores 800 + 20 × 4.0 = **880**. The success always beats the failure with return 12.5, because any success scores above 800 and a failure's return is small by comparison.

**Part 11, section 11.3 (fall score).** Speed = 0.12 / 6 = 0.02 m/s. Credit = 0.4 × min(0.02 / 0.03, 1) = 0.267. The fall term is −0.8 × (1 − 0.5 × 6 / 15) = −0.64. The fall score is **−0.37** before the drift and stillness terms. A run that walks 0.3 m in 15 s without falling has dxn = 0.2, so its score is **0.20** before penalties. **The no-fall run scores higher.** The fall replaces the distance term with the credit term, so this comparison uses the credit formula in `rl/walk_cma_cal.py` line 112.

</details>

<details open>
<summary> <b>Appendix C: Short answers to the checkpoints and the open exercises</b></summary>

Each answer is short and points to the section that supports it. Items marked **(needs a run)** or **(needs the robot)** cannot be answered from the repository alone. Calculations are in Appendix B.

**Part 0 checkpoint**

1. Three joints: `hip_l` and `hip_r` are hinges; `lift` is the slide (Figure 0.2).
2. An observation is what the policy sees (28 numbers). An action is what it outputs (3 numbers: left hip, right hip, lift).
3. An episode is one attempt from a start pose, up to 120 decisions (12 s). The return is the discounted sum of its rewards (Part 4).
4. A `.pt` file is a PyTorch checkpoint: a dictionary with `net`, `onorm`, `pnorm`, `args` and `it` (section 1.9).
5. Print the two versions, for example `python -c "import torch, mujoco; print(torch.__version__, mujoco.__version__)"`, and compare them with the pins `torch==2.14.1` and `mujoco==3.17.0`.
6. Mode 2 means the learned network runs on every attempt. A 0/12 result means the firmware path failed to stand in that mode. It does not by itself show that the policy is bad.
7. The document uses Python 3.11 (README) and the project's `.venv` uses 3.14.11. A bare `python` uses whichever interpreter comes first on your `PATH`. Check it with `python -V`.

**Part 1 exercise and checkpoint**

- **1.11 (needs a run).** Look for the success count per start pose and `tsucc` in the first command. The smoke test should write one row per iteration to `runs/smoke/log.csv`.
1. 28 numbers: command (2), clock (2), current frame (12), previous frame (12). The critic adds 18 privileged values, for 46 in total.
2. One decision is 5 base steps (100 ms). An episode is 600 base steps, which is 120 decisions.
3. Processes run on separate cores. Threads share one Python interpreter, so the simulation steps would not run in parallel.
4. `args` records the training configuration.
5. The defaults in the code change over time. The `args` stored in the checkpoint are the settings that actually produced it.

**Part 2 exercise and checkpoint**

- **2.9.** The time slot must read 0.1 at decision 10. The up and gyro values depend on the start pose, so compare them with the viewer, not with a fixed number.
- Accelerometer-only case: while the robot is being moved or accelerated, the accelerometer reads motion plus gravity, so the up vector is wrong. The gyro is needed to tell them apart.
1. Slot 0 holds the get-up time, scaled as `min(t/10, 1.5)`.
2. It is stored as `-up` so that an upright robot gives `(0, 0, -1)`.
3. `'meas'` uses servo read-back. `'cmd'` uses the last commanded targets. The export and evaluation settings use `'cmd'`, so the final checkpoint is read in that mode.
4. `imu_clip` limits the simulated IMU to the range a real sensor can produce. Without it, the policy could learn from values the robot will never report.
5. The firmware computes the up vector (from the Mahony filter), the gyro scale and the time; it reads the hip and lift values from the servo read-back.

**Part 3 exercise and checkpoint**

- **3.9.** Worked in the text: 0.5 gives 1.20 rad, 235 counts, and 15 base steps for the jump from −0.5 to +0.5.
- Plant-mix case: a policy trained on the calibrated plant alone can learn that plant's exact gains and delay. The real robot differs, so the policy has to be trained on a mixture (`plant_mix = 0.5`) to cope with variation.
1. Action +1.0 for the lift means the target is +14 mm.
2. Clipping, rate limiting and quantisation sit between the output and the servo (Figure 3.6). The servo cannot take a raw value, and the policy was trained with these limits.
3. A count is 300/1024 degrees, which is 0.293°. The smallest hip change is one count, about 0.0051 rad.
4. `log_std` lets training start with wide exploration and shrink it as the policy converges (Figure 3.4).
5. The firmware must reproduce the scaling (2.4 rad, 14 mm), the clip, the rate limit and the mapping (`kHipDir`, `swap`). The network learned those meanings. The random dead-band and delay are training noise and do not need to be copied.

**Part 4 exercise and checkpoint**

- **4.11.** Worked in the text: 0.05 per decision, 6.0 for 120 decisions, about 4.7 extra for a stand at 12 s instead of 2.7 s. A term that discourages falling after success is the fall or stability penalty. A term needed only before success is progress.
- **4.10.** Worked in Appendix B (38.86 and 6.45).
1. Progress is a change in a potential, so the sum over a path depends only on the start and end states. Looping cannot earn reward. The code has no discount in the shaping term, so this holds only approximately (section 4.3).
2. Success requires the robot to be upright (`up_dot > 0.97`), above the ground (height over 0.066 m), and nearly still (angular speed below 0.6 rad/s), held for 1.0 s. The +30 bonus is paid once.
3. The torque term (`0.01‖τ/τ_nom‖²`) teaches the policy to save the servos.
4. Check the per-term breakdown first (Figure 4.2). A penalty that was weakened, or success that is never reached, usually explains it.
5. The weights define the return. A checkpoint trained with other weights answers a different question, so the weights must be recorded with it.

**Part 5 exercise and checkpoint**

- **5.9 and 5.10.** Worked in Appendix B and the text (λ = 0.99 gives a 100-decision horizon; ratio 1.22; learning rate 1.0 × 10⁻⁴).
1. Clipping makes gains from large ratio changes worthless, so each update stays local. It is simpler and more stable than a hard constraint that has to be tuned.
2. The raw sampled action is stored because the log-probability belongs to that action. Storing the clipped action would give a wrong log-probability. `act_pen` penalises the difference between the two.
3. λ = 0 makes the advantage a one-step error. It has low variance but high bias, because it relies entirely on the critic's accuracy.
4. Normalising keeps the step size stable whatever the scale of the reward.
5. A KL above `2 × kl_target` makes the code divide the learning rate by 1.5. If it were left high, one update could move the policy far enough to undo its success.

**Part 6 exercise and checkpoint**

- **6.9 (needs the log).** Appendix B gives the timing: 1.39 s per iteration and about 18.5 min for 800 iterations.
- **6.10.** Items 2 and 3 need your `log.csv`. For item 3, `lr` stays at 5 × 10⁻⁴ because the rule only lowers it when KL is high (section 5.6). For item 4: `succ` at 0.1 is above zero, so `best.pt` is replaced only when the score reaches a new best. It would then stop changing after iteration 60, and you should confirm this by reading the rule in 6.6.
1. Keep each run in its own `--out` folder, and keep its `args` and versions with the checkpoint.
2. The return is averaged over finished episodes. An episode lasts 120 decisions and the first rollout covers only 48, so the first iterations have no finished episode.
3. While success is zero, every save ties the best, so `best.pt` is overwritten each time and equals `last.pt`.
4. `--init` restores the network weights and the normalisers. It does not restore the optimiser state, and the iteration counter restarts.
5. The new run opens `log.csv` for writing, which replaces the old file. Copy the old log before a warm start.

**Part 7 exercise and checkpoint**

- **7.10.** Wilson intervals: 10/12 gives 0.552 to 0.953, and 12/12 gives 0.758 to 1.0. They overlap, so 12/12 is not significantly better. For a ±3 % half-width at p = 0.95, n = 1.96² × 0.95 × 0.05 / 0.03² ≈ 203 episodes per cell. The `weak` row (35/36) lies inside the training range (Figure 7.3), so it does not test generalisation. A real stand can be faster while no more reliable if the policy moves its hips harder but still succeeds in the same cases.
1. Sampling adds noise. The evaluation should measure the action the policy intends, so the result repeats.
2. Both controllers see the same seeds, so any difference comes from the controller, not the start pose.
3. Success is a held stand within the horizon. The 30 s horizon gives a slow policy time to finish, so a failure is a real failure and not a timeout.
4. It lies inside the training range, so it tests nothing new.
5. Overlapping intervals cannot rank the two controllers.
6. Two examples: IMU mounting and noise (test by rotating the robot through known angles and comparing readings), and battery or servo voltage under load (test by logging the servo load on a bench supply).

**Part 8 exercise and checkpoint**

- **8.8.** Item 2 is worked in Appendix B (2.5). Item 1: the export and the firmware copy come from the same checkpoint and the same code, so the bytes should match. Item 3: dividing by a small σ (here 0.2) makes a large weight. The C and Python results agree to about 10⁻⁷, far below the error that matters. Item 4: adding a penalty on the raw output, or training with the clip in mind, would reduce it; re-run the parity test and the gate checks afterwards.
1. Folding removes a separate step from the robot code, so there is less that can be wrong, and the normaliser becomes fixed numbers.
2. The parity test uses the generated weights header `tars_rl_getup_nn_weights.h`, through `firmware/sim_wrapper.c`, which includes `tars_rl_core.h`.
3. The Python reference must apply the same ±10 clip as the C code. Otherwise a valid difference looks like a bug.
4. Mode 1 tries the learned network on attempts 1 and 3, and keyframes on attempt 2, with the state machine's timeouts as the fallback. The network never runs without this glue, because the glue handles timeouts and falls.
5. Gate G4 (on-robot checks) is not passed. It matters more than the export and parity tests, because the simulator cannot show how the real servos and IMU behave.

**Part 9 exercises and checkpoint**

- **9.8.** Item 1: about 12 min per 500-iteration run at 1.4 s per iteration (measured on 4 × 8, not on 8 × 32). At $0.03 per hour, ten runs of about 0.2 h each cost about $0.06 in total, and they run in parallel. Assumptions: the CPU Upgrade price in the doc, runs on the same speed, and no queue time. Item 2: a token written into `command` appears in logs and the job history. Secrets are stored separately. Item 3: (a) the `env_kw` check in 9.6, step 2; (b) the package-version check in 9.6, step 1.
1. A single run takes about 20 minutes locally, so the cloud gains little. It helps when many runs are needed at once.
2. You pay for the hardware while the job runs, from start to finish or timeout (default 30 min).
3. The job-submission function (`run_job` in the doc) returns a job handle. Its name and parameters are not verified in this repository, so check them in the Hugging Face documentation first.
4. The cloud image may differ, so only a check on your PC is trusted.
5. Verify the Hugging Face parameter names, the pinned packages in the cloud image, and how the token is passed.

**Part 10 exercises and checkpoint**

- **10.15.** Item 1: the robot task runs every 2 ms, so 100 ms gives 50 loops per decision. Item 2: IMU → `tars_rl_update` → `tars_ctrl_step` → `getup_nn_cb` → `tars_mlp_forward_static` → `WritePos` (`motor.cc`). Only `WritePos` touches hardware (the UART). Item 3: it avoids ESP-IDF headers so it compiles on a PC and runs in the simulator tests. Item 4: this breaks the board isolation rules (one board per change, and each board's pins only in its own `board_config.h`). The Tars button belongs in `boards/tars/board_config.h`.
- **10.7, 10.9, 10.11, 10.12, 10.13, 10.14.** Worked in Appendix B.
- **10.8 (zero position, moved legs).** Item 1: the stored zeros no longer match the physical pose, so every command lands offset. Check the boot log and do a bench stand before trusting a get-up test.
- **10.8 (`zeropos [1]: 40`).** A zero outside the window the calibration accepts means that servo is not where the calibration expects. The robot is not safe to test. Repeat the servo-zero step with the leg held in its stance pose.
- **10.10 (auto mode).** Four seconds after power-up, the robot enters the learned mode (`auto` 2). It refuses to do so without IMU axis calibration, and a manual mode switch cancels the autostart.
1. Pins: servo bus TX 46 and RX 38; IMU SDA 14 and SCL 48.
2. Core 0. Its stack is larger because it runs the control logic and the network forward pass.
3. `getup_nn_cb`, which calls the network forward pass.
4. The runtime does not depend on ESP-IDF, so it can be compiled and tested on a PC.
5. Left hip is servo index 0 (ID 1), right hip is index 1 (ID 2). `swap` exchanges them.
6. The IMU upright reference and the servo zeros. Both are stored in NVS.
7. Mode 1 on the first attempt: the attempt counter is 0 before the first attempt, so the network runs (`attempts % 2 == 0`).
8. The learned-mode tool. Calibrate first, run with `dry_run=1` and check the history and commands, and only then set `dry_run=0`.
9. `GETUP2A`, then `GETUP2B` and `GETUP2C`.
10. Eight keyframes over 2.4 s. The exact exit rule after the keyframes is in `tars_ctrl.c` (not re-checked for this answer), so read it there before relying on it.
11. The firmware copies the hip and lift targets (frame slots 6 to 8) into the previous-action slots (9 to 11). Training puts the previous action in those slots.
12. The firmware's still-to-start test is a gyro reading below 0.3 rad/s. The simulator's upright test is `up_dot > 0.97`, with the stability rule above.
13. Error records are in the NVS partition `errors` (`tars_error_log.cc`). A dry-run start is history kind 1 (mode ON, `to` = dry run).

**Part 11 exercises and checkpoint**

- **11.1, 11.2, 11.3.** Worked in Appendix B. The gait cycle is 0.661 s, the keyframe interpolation uses keyframes 6 and 7, and a success at 3.0 s scores 880.
1. Tracked data is in `data/` and `calib/`. Ignored outputs are in `runs/`. (`checkpoints/` is tracked as well.)
2. The 28 numbers are 14 hip keyframes followed by 14 lift keyframes. Each is in [−1, 1]; a hip value of 1.0 means 2.4 rad and a lift value of 1.0 means 0.014 m.
3. The offset `q0`, the two-harmonic sinusoid, and the balance feedback (`kp`, `kd`).
4. Every success scores above 800, and a failure scores only its return, which is far lower.
5. A gait must work across all randomised episodes. An average would hide a rare fall that the robot could hit.
6. The header names the generator script and its input. A reader must regenerate it with that script, because a hand edit is overwritten on the next run.
7. The fall penalty depends on the time survived before the fall. The fall credit rewards forward speed, so the search does not prefer a slow fall to an early one.

**Part 12 exercises and checkpoint**

- **12.7 (run note).** Record the command with all its flags, the git commit (`git rev-parse HEAD`), the Python version (`python -V`), the package versions, and the SHA-256 of each checkpoint and keyframe file. The repository records the seeds and the pinned packages. It does not record the commit, the hashes or the Python version, so you must add those.
- **12.8 (git status).** Commit with the document: the walkthrough files. Commit separately: changes to shared code, each in its own commit. Leave out: `runs/`, `.venv/`, `.build/`, `media/` and `build-config.sh`.
1. `rl/ppo_getup.py` starts training. `sim/getup_env.py` defines the reward.
2. `rl/test_c_loop.py` runs the firmware controller in the simulator loop. `rl/eval_getup.py` runs only the Python policy.
3. `rl/export_c.py` folds the normalisation into the first layer. On the robot, `tars_mlp_forward_static` (called by `getup_nn_cb`) runs the network.
4. `main/boards/tars/board_config.h` holds the Tars servo pins. No other board's file changes in the same change, because of the board-isolation rule (CLAUDE.md, rule 1).
5. Two things not covered: the walking gait's results on the robot, and the real-robot evidence for gates G4 and G5.
6. The four things are the random seeds, the package versions, the code version, and the output files. The repository records the seeds and the pinned packages. It does not record the code version, the hashes or the machine.
7. `runs/` and the other ignored folders are not tracked. Before committing `build-config.sh`, check that it holds no personal paths or secrets, and leave it out by default.

</details>
