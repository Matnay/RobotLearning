# DLM Assignment 2: Learned Dynamics and Planning

**Status: problem summary only.** The available copy of the notebook is the unfilled template, so there is
no solution code and there are no results here yet.

Starter code and data: [xsj01/DLM_A2](https://github.com/xsj01/DLM_A2).

![Robot arm pushing a disk into the goal](figures/pushing_demo.gif)

*Demo GIF from the assignment's starter code.*

## Problem

A robot arm pushes a disk into a circular goal on a tabletop (PyBullet). Learn how pushes move the disk from
random-push data, then plan pushes through the learned model. Motion is 2-D and quasi-static, and orientation
is ignored.

## Method the assignment asks for

1. **One-step model (MLP).** Work in the pusher's frame and predict the change in object position:
   `Δs = f(s - q, q' - q)`, where `s` is the object position and `q`, `q'` are the current and next pusher
   positions. Scale by the assumed standard deviations: 1 for `s - q`, 0.1 for `q' - q` and 0.1 for `Δs`.
2. **Multi-step prediction.** Apply the one-step model repeatedly along the pusher trajectory.
3. **Objective.** Signed distance to the goal circle: `J = ||s - g|| - r`. The code is given the goal's
   *diameter*, so `r` is half of `goal_size`.
4. **Random shooting.** Sample straight pushes, predict where each leaves the disk, keep the lowest `J`.
5. **Trajectory optimization.** Take the best k samples and refine their endpoints by gradient descent
   through the model (Adam, 30 iterations), clamped to the table.

## Targets

| Part | Target |
|---|---|
| Multi-step prediction error (L1) | below 1e-2 |
| Random shooting, average reward | 0.6 after 5 pushes |
| Trajectory optimization, average reward | 0.7 within 3 pushes |

## Experiments still to run

- Sampling: `n_sample` or `n_opt`, at least 5 values.
- Optimizer: `n_iter` or learning rate `gamma` at 5 values, or 3 different optimizers.
- Bonus: does lower prediction error give better rollouts?
