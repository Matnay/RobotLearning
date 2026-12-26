"""Train the dynamics model and evaluate the planners.

Run from the root of the starter repo (https://github.com/xsj01/DLM_A2), which has the data and simulator:

    python /path/to/run.py train --epochs 100
    python /path/to/run.py plan --agent shoot
    python /path/to/run.py plan --agent opt --n-opt 8
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import torch
from nfd.utils.utils import load_config

from dynamics import DynamicsPrediction


def train_model(args):
    from helper import train

    cfg = load_config("cfg/train.yaml")
    cfg.n_epoch = args.epochs  # cfg.gpu stays on: the starter's Trainer fails on the CPU
    torch.manual_seed(cfg.train.seed)
    history = train(DynamicsPrediction(cfg), cfg, name=args.model)
    save(args.out or f"results/train_{args.model}.json", history)
    print(f"best multi-step error: {min(history['error_multi']):.2e}")


def plan(args):
    from nfd.eval import Evaluator
    from planning import OptAgent, ShootAgent

    cfg = load_config("cfg/eval.yaml")
    cfg.gpu = False  # the network is tiny, and this lets several evaluations run side by side
    cfg.n_sample, cfg.n_opt, cfg.n_iter, cfg.gamma = args.n_sample, args.n_opt, args.n_iter, args.gamma
    if args.agent == "shoot":
        agent = ShootAgent(cfg)
    else:
        agent = OptAgent(cfg, getattr(torch.optim, args.optimizer))
    agent.name += f"_{args.model}"
    agent.set_model(f"ckpt/{args.model}/model_best.pt")
    reward = Evaluator(cfg).eval(agent, N=args.scenes)["reward"]
    save(args.out or f"results/{agent.name}.json", {"name": agent.name, "reward": reward.tolist()})
    print(agent.name, "mean reward after each push:", reward.mean(axis=0).round(3))


def save(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "plan"])
    parser.add_argument("--model", default="mlp", help="checkpoint name under ckpt/")
    parser.add_argument("--out", help="where to write the results JSON")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--agent", choices=["shoot", "opt"], default="opt")
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--n-sample", type=int, default=256)
    parser.add_argument("--n-opt", type=int, default=4)
    parser.add_argument("--n-iter", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--optimizer", default="Adam", help="any torch.optim class")
    args = parser.parse_args()
    train_model(args) if args.command == "train" else plan(args)
