# DLM Assignment 2: Learned Dynamics and Planning

An implementation of the assignment's dynamics model and planners.
Code: [`dynamics.py`](dynamics.py), [`planning.py`](planning.py), [`run.py`](run.py).

Starter code and data: [xsj01/DLM_A2](https://github.com/xsj01/DLM_A2).

![Robot arm pushing a disk into the goal](figures/pushing_demo.gif)

*Demo GIF from the assignment's starter code.*

## Problem

A robot arm pushes a disk into a circular goal on a tabletop (PyBullet). Learn how pushes move the disk from
random-push data, then plan pushes through the learned model. Motion is 2-D and quasi-static, and orientation
is ignored.

## Method

1. **One-step model (MLP).** Work in the pusher's frame and predict the change in object position:
   `Δs = f(s - q, q' - q)`, where `s` is the object position and `q`, `q'` are the current and next pusher
   positions. Scale by the assumed standard deviations: 1 for `s - q`, 0.1 for `q' - q` and 0.1 for `Δs`.
2. **Multi-step prediction.** Apply the one-step model repeatedly along the pusher trajectory.
3. **Objective.** Signed distance to the goal circle: `J = ||s - g|| - r`. The code is given the goal's
   *diameter*, so `r` is half of `goal_size`.
4. **Random shooting.** Sample straight pushes, predict where each leaves the disk, keep the lowest `J`.
5. **Trajectory optimization.** Take the best k samples and refine their endpoints by gradient descent
   through the model (Adam, 30 iterations), clamped to the table.

## Results

Model trained for 100 epochs; planners evaluated in simulation on 20 random scenes. A reward of 1 means the disk
is fully inside the goal.

| Part | Target | Result |
|---|---|---|
| Multi-step prediction error (L1) | below 1e-2 | **5.0e-3** |
| Random shooting, average reward | 0.6 after 5 pushes | **0.92** |
| Trajectory optimization, average reward | 0.7 within 3 pushes | **0.97** |

| Average reward after push | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Random shooting (256 samples) | 0.02 | 0.39 | 0.73 | 0.86 | 0.92 |
| Trajectory optimization (256 samples, best 4 refined) | 0.08 | 0.83 | 0.97 | 0.99 | 0.99 |

Refining the sampled pushes by gradient descent reaches the goal in fewer pushes than sampling alone.

## Running it

From the root of the starter repo, with its requirements installed (training needs a GPU):

```bash
python /path/to/run.py train --epochs 100
python /path/to/run.py plan --agent shoot
python /path/to/run.py plan --agent opt
```
