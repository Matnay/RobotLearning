"""Plan straight pushes through the learned dynamics model."""
import torch
from nfd.agents import BaseAgent

from dynamics import DynamicsPrediction

# Pushes that start closer to the object than this would begin in contact with it.
MIN_START_DISTANCE = 0.047


def planning_objective(states, goal_pos, goal_size):
    """Signed distance from the object to the goal circle. states: (..., 1, 2). goal_size: diameter."""
    return (states - goal_pos).norm(dim=-1).mean(dim=-1) - goal_size / 2


def sample_endpoints(n, bounds, margin=0.05, distance_range=(0.2, 0.8)):
    """Sample n (start, end) pairs inside the shrunken bounds, with push lengths in distance_range."""
    bounds = torch.as_tensor(bounds, dtype=torch.float)
    low, high = bounds[:, 0] + margin, bounds[:, 1] - margin
    kept, count = [], 0
    while count < n:
        pairs = low + (high - low) * torch.rand(2 * n, 2, 2)
        length = (pairs[:, 1] - pairs[:, 0]).norm(dim=-1)
        pairs = pairs[(length >= distance_range[0]) & (length <= distance_range[1])]
        kept.append(pairs)
        count += len(pairs)
    return torch.cat(kept)[:n]


def endpoints2trajectory(endpoints, horizon):
    """(B, 2, 2) endpoints -> (B, horizon + 1, 2) evenly spaced points. Differentiable."""
    w = torch.linspace(0, 1, horizon + 1, device=endpoints.device, dtype=endpoints.dtype)[None, :, None]
    return endpoints[:, :1] * (1 - w) + endpoints[:, 1:] * w


class ShootAgent(BaseAgent):
    """Random shooting: simulate many random pushes in the model and execute the best one."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.n_sample = cfg.n_sample
        self.horizon = cfg.horizon
        self.pred = DynamicsPrediction(cfg)
        self.name = f"shoot_n{cfg.n_sample}"

    def set_model(self, model_path):
        self.pred.set_model(model_path)

    def cost(self, endpoints, object_pos, goal_pos, goal_size):
        final = self.pred(object_pos, endpoints2trajectory(endpoints, self.horizon))
        return planning_objective(final, goal_pos, goal_size)

    def starts_clear(self, endpoints, object_pos):
        return (endpoints[:, 0] - object_pos).norm(dim=-1) >= MIN_START_DISTANCE

    def sample(self, object_pos):
        endpoints = sample_endpoints(self.n_sample, self.bounds[:2]).to(self.device, self.dtype)
        return endpoints[self.starts_clear(endpoints, object_pos)]

    def to_numpy(self, endpoints):
        return endpoints2trajectory(endpoints[None], self.horizon)[0].detach().cpu().numpy()

    @torch.no_grad()
    def trajectory_generation(self, object_pos, goal_pos, goal_size):
        endpoints = self.sample(object_pos)
        return self.to_numpy(endpoints[self.cost(endpoints, object_pos, goal_pos, goal_size).argmin()])


class OptAgent(ShootAgent):
    """Random shooting, then gradient descent on the endpoints of the n_opt best pushes."""

    def __init__(self, cfg, optimizer=torch.optim.Adam):
        super().__init__(cfg)
        self.n_opt = cfg.n_opt
        self.n_iter = cfg.n_iter
        self.gamma = cfg.gamma
        self.optimizer = optimizer
        self.name = f"opt_n{cfg.n_sample}_k{cfg.n_opt}_it{cfg.n_iter}_lr{cfg.gamma}_{optimizer.__name__}"

    def trajectory_generation(self, object_pos, goal_pos, goal_size):
        args = (object_pos, goal_pos, goal_size)
        endpoints = self.sample(object_pos)
        with torch.no_grad():
            top = self.cost(endpoints, *args).topk(self.n_opt, largest=False).indices
        x = endpoints[top].clone().requires_grad_(True)
        optimizer = self.optimizer([x], lr=self.gamma)

        best_cost, best = float("inf"), None
        for i in range(self.n_iter + 1):
            cost = self.cost(x, *args)
            # Descent can move a start into the object; never execute such a push.
            valid = cost.detach().masked_fill(~self.starts_clear(x.detach(), object_pos), float("inf"))
            if valid.min() < best_cost:
                best_cost, best = valid.min().item(), x.detach()[valid.argmin()].clone()
            if i == self.n_iter:
                break
            optimizer.zero_grad()
            cost.sum().backward()  # the pushes are independent, so each gets its own gradient
            optimizer.step()
            self.clamp(x)
        return self.to_numpy(best)
