"""Behavioral-cloning policies from DLM Assignment 1: MLP, LSTM and diffusion.

Condensed from the submitted notebook; architectures and hyperparameters are as submitted.
All three share one interface, which the course's helper.train() / helper.rollout() call:

    train_on_batch(batch, validate) -> loss   batch["obs"]: (B, T, obs_dim), batch["actions"]: (B, T, act_dim)
    get_action(obs) -> actions                obs: (B, T_obs, obs_dim)
"""
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.epoch = 0  # advanced by helper.train(), used to name checkpoints

    def loss(self, batch):
        raise NotImplementedError

    def after_step(self):
        pass

    def train_on_batch(self, batch, validate):
        with torch.set_grad_enabled(not validate):
            loss = self.loss(batch)
        if not validate:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.after_step()
        return loss.detach()

    def reset(self):
        """Called at the start of every rollout."""

    def set_eval(self):
        self.eval()

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.epoch = int(path.split("_")[-1].split(".")[0])
        self.load_state_dict(torch.load(path, map_location=self.device))


class MLPPolicy(Policy):
    """Current observation -> action. Trained with seq_len=1."""

    def __init__(self, obs_dim, act_dim, hidden_dims=(1024, 1024), lr=1e-5):
        super().__init__()
        # As submitted: no activation after the input layer, and one more hidden
        # Linear than len(hidden_dims) suggests.
        layers = [nn.Linear(obs_dim, hidden_dims[0])]
        for i, dim in enumerate(hidden_dims):
            layers += [nn.Linear(hidden_dims[max(i - 1, 0)], dim), nn.ReLU()]
        self.mlp = nn.Sequential(*layers, nn.Linear(hidden_dims[-1], act_dim))
        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def loss(self, batch):
        return F.mse_loss(self.mlp(batch["obs"]), batch["actions"])

    @torch.no_grad()
    def get_action(self, obs):
        return self.mlp(obs)


class RNNPolicy(Policy):
    """LSTM over the observation history. Train with seq_len == horizon."""

    def __init__(self, obs_dim, act_dim, hidden_dim=400, num_layers=2, horizon=10, lr=1e-4):
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(obs_dim, hidden_dim, num_layers, bias=False, batch_first=True)
        self.head = nn.Linear(hidden_dim, act_dim)
        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.reset()

    def reset(self):
        self.hidden = None  # nn.LSTM treats None as zeros
        self.steps = 0

    def loss(self, batch):
        x, _ = self.lstm(batch["obs"])  # each training window starts from a zero state
        return F.mse_loss(self.head(x), batch["actions"])

    @torch.no_grad()
    def get_action(self, obs):
        x, self.hidden = self.lstm(obs, self.hidden)
        self.steps += 1
        if self.steps == self.horizon:  # never run longer than the training window
            self.reset()
        return self.head(x)


class DiffusionPolicy(Policy):
    """DDPM over action chunks, conditioned on the last obs_horizon observations.

    Trained to predict the noise added to a pred_horizon-long action chunk; at test time
    it denoises from Gaussian noise and executes action_horizon actions before replanning.
    Train with seq_len == pred_horizon.

    noise_pred_net is ConditionalUnet1D(input_dim=act_dim, global_cond_dim=obs_horizon * obs_dim)
    from the course's helperModels.py.
    """

    def __init__(self, noise_pred_net, act_dim, denoising_steps=100, obs_horizon=2,
                 pred_horizon=16, action_horizon=8, lr=1e-4):
        super().__init__()
        from diffusers import DDPMScheduler
        from diffusers.training_utils import EMAModel

        self.act_dim = act_dim
        self.denoising_steps = denoising_steps
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.noise_pred_net = noise_pred_net.to(self.device)
        self.scheduler = DDPMScheduler(
            num_train_timesteps=denoising_steps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        self.optimizer = torch.optim.Adam(self.noise_pred_net.parameters(), lr=lr)
        self.ema = EMAModel(parameters=self.noise_pred_net.parameters(), power=0.75)
        self.ema.to(self.device)

    def condition(self, obs):
        return obs[:, :self.obs_horizon].flatten(start_dim=1)

    def loss(self, batch):
        actions = batch["actions"]
        noise = torch.randn_like(actions)
        t = torch.randint(0, self.denoising_steps, (actions.shape[0],), device=actions.device)
        noisy = self.scheduler.add_noise(actions, noise, t)
        pred = self.noise_pred_net(sample=noisy, timestep=t, global_cond=self.condition(batch["obs"]))
        return F.mse_loss(pred, noise)

    def after_step(self):
        self.ema.step(self.noise_pred_net.parameters())

    @torch.no_grad()
    def get_action(self, obs):
        # Sample with the EMA weights, then put the training weights back.
        train_weights = deepcopy(self.noise_pred_net.state_dict())
        self.ema.copy_to(self.noise_pred_net.parameters())
        self.noise_pred_net.eval()

        cond = self.condition(obs)
        x = torch.randn((obs.shape[0], self.pred_horizon, self.act_dim), device=obs.device)
        self.scheduler.set_timesteps(self.denoising_steps)
        for t in self.scheduler.timesteps:
            eps = self.noise_pred_net(sample=x, timestep=t, global_cond=cond)
            x = self.scheduler.step(model_output=eps, timestep=t, sample=x).prev_sample

        self.noise_pred_net.load_state_dict(train_weights)
        start = self.obs_horizon - 1  # the chunk starts at the oldest conditioning observation
        return x[:, start:start + self.action_horizon]

    def save(self, path):
        super().save(path)
        torch.save(self.ema.state_dict(), path.replace(".pth", "ema.pth"))

    def load(self, path):
        super().load(path)
        self.ema.load_state_dict(torch.load(path.replace(".pth", "ema.pth"), map_location=self.device))
