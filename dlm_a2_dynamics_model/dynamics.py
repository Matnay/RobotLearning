"""Learned pushing dynamics: a one-step MLP, rolled out along a pusher trajectory."""
import torch
import torch.nn as nn

# Assumed standard deviations, used to scale the network's inputs and output.
STATE_STD = 1.0   # object position relative to the pusher
ACTION_STD = 0.1  # pusher motion in one step
DELTA_STD = 0.1   # object motion in one step


class DynamicsMLP(nn.Module):
    """Predicts the next object position from one pusher step."""

    def __init__(self, state_dim=2, action_dim=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, object_pos, pusher_traj):
        """object_pos: (B, 2). pusher_traj: (B, 2, 2), the current and next pusher position."""
        pusher, next_pusher = pusher_traj[:, 0], pusher_traj[:, 1]
        # Working in the pusher's frame makes the model independent of where on the table it is.
        state = (object_pos - pusher) / STATE_STD
        action = (next_pusher - pusher) / ACTION_STD
        delta = self.net(torch.cat([state, action], dim=-1)) * DELTA_STD
        return object_pos + delta


class DynamicsPrediction(nn.Module):
    """Applies the one-step model repeatedly along a pusher trajectory."""

    def __init__(self, args=None):
        super().__init__()
        use_gpu = args["gpu"] if args else torch.cuda.is_available()
        self.device = torch.device("cuda" if use_gpu else "cpu")
        self.mlp = DynamicsMLP().to(self.device)

    def set_model(self, model_path):
        self.mlp = torch.load(model_path, map_location=self.device, weights_only=False).mlp
        self.mlp.to(self.device).eval()

    def forward(self, state, pusher_traj):
        """state: (B, 1, 2), or (1, 2) to share one start. pusher_traj: (B, T, 2). Returns (B, 1, 2)."""
        if state.dim() == 2:
            state = state.expand(pusher_traj.shape[0], 1, 2)
        pos = state[:, 0]
        for t in range(pusher_traj.shape[1] - 1):
            pos = self.mlp(pos, pusher_traj[:, t:t + 2])
        return pos[:, None]
