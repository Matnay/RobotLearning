# DLM Assignment 1: Behavioral Cloning

Three behavioral-cloning policies on [robomimic](https://arxiv.org/abs/2108.03298) low-dimensional
datasets, simulated in [robosuite](https://arxiv.org/abs/2009.12293). Distilled from the notebook
submitted in March 2024 for *Deep Learning for Robotics*. Code: [`policies.py`](policies.py).

| Lift (easy) | Square (medium) | Tool Hang (hard) |
|---|---|---|
| ![Lift](figures/task_lift.gif) | ![Square](figures/task_square.gif) | ![Tool Hang](figures/task_tool_hang.gif) |

*Task GIFs from the [robomimic](https://github.com/ARISE-Initiative/robomimic) docs.*

## Setup

- **Observations:** object state, end-effector position (3) and quaternion (4), gripper (2).
  Object state is 10-D for Lift, 14-D for Square and 44-D for Tool Hang, so inputs are 19-, 23- and 53-D.
- **Actions:** 7-D (6-DoF delta motion and gripper).
- **Data:** proficient-human (PH) or mixed-quality multi-human (MH) demonstrations. Square PH has 200.
- **Metric:** task success rate over 50 rollouts.

`policies.py` does not run the simulator by itself. It plugs into the course's `helper.py` (data
loading, training, rollouts) and `helperModels.py` (`ConditionalUnet1D`), which are not copied here:

```python
from helper import load_data_for_training, train, rollout
from policies import RNNPolicy

keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
train_loader, valid_loader = load_data_for_training(path, keys, seq_len=10, batch_size=100)
model = RNNPolicy(obs_dim=23, act_dim=7, horizon=10)
train(model, train_loader, valid_loader, num_epochs=500, save_path=out)
rollout(model, path, horizon=400, obs_keys=keys, num_rollouts=50)  # diffusion: also obs_len=2
```

## Results on Square PH

| Policy | Idea | Training | Target | Success |
|---|---|---|---|---|
| MLP | current observation to action, MSE | 251 epochs, `seq_len=1`, lr 1e-5 | 40% | **44%** |
| LSTM | 2 layers of 400 units, state reset every 10 steps | 500 epochs, `seq_len=10`, lr 1e-4 | 70% | **80%** (epoch 350) |
| Diffusion | DDPM on 16-step action chunks, executes 8 | 51 epochs, `seq_len=16`, lr 1e-4, EMA | 50% | **72%** (epoch 50) |

Takeaways from the submission:

- **Loss does not predict success.** Training and validation loss kept falling with no visible link to
  success rate, so the best checkpoint could only be found by running rollouts.
- **History helps.** The LSTM's motion was smoother and more consistent than the MLP's, which was jittery
  and replanned poorly.
- **More epochs can hurt.** LSTM success was good from about epoch 150 and dropped at 400, read as overfitting.
- **Diffusion needed far fewer epochs** than the other two. The submission credited stable training and a
  smoother loss landscape.

## Experiment 1: task difficulty and MLP width

**Hypothesis:** a wider MLP helps on harder tasks and hurts on easier ones.

| Hidden width (2 layers) | Lift (easy) | Square (medium) | Tool Hang (hard) |
|---|---|---|---|
| 512 | 98% | 20% | 0% |
| 1024 | 98% | **56%** | 0% |
| 2048 | 80% | 34% | **6%** |

![Success rate vs MLP width](figures/mlp_hidden_dim.png)

**Submitted conclusion:** supported. 512 units are enough for Lift, and 2048 overfits. Square peaks at 1024.
Only 2048 ever completes Tool Hang, which needs long, precise insertion.

## Experiment 2: data quality and denoising steps

**Hypothesis:** too few denoising steps hurt on suboptimal data, and too many hurt on both datasets.

Square, 51 epochs, 50 rollouts averaged over 2 runs.

| Denoising steps | PH | MH |
|---|---|---|
| 5 | 0% | 0% |
| 10 | 84% | 80% |
| 25 | **85%** | **84%** |
| 50 | 80% | 82% |
| 100 | 72% | 72% |
| 150 | 66% | 56% |

![Success rate vs denoising steps](figures/diffusion_denoising_steps.png)

**Submitted conclusion:** supported. About 25 steps balances coarse motion against fine detail, and beyond that
the model fits high-frequency jitter. More denoising steps do not mean better task success.

## Experiment 3: LSTM sequence length

**Hypothesis:** longer sequences help on hard tasks and make no difference on easier ones.

| Horizon | Square | Tool Hang |
|---|---|---|
| 10 | **94%** | 0% |
| 15 | 80% | 8% |
| 20 | 80% | **22%** |
| 25 | 80% | 20% |

![Success rate vs LSTM horizon](figures/rnn_horizon.png)

**Submitted conclusion:** supported. Tool Hang is a long task and gains from more context up to about 20
steps. Square does not need it, and longer windows may add spurious correlations.

## Implementation notes

- `MLPPolicy` keeps two quirks of the submission: no activation after the first layer, and one more hidden
  layer than `hidden_dims` suggests.
- The submitted LSTM also counted steps during training. That had no effect, so it is gone.
