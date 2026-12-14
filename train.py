import argparse
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

from actions import decode_action
from agent import DEVICE, DQNAgent
from environment import ChessEnv
from opponents import greedy_opponent, minimax_opponent, random_opponent
from train_value import run_pretraining, run_td_leaf
from model import VALUE_MODELS

SEED = 1
SAVE_FREQ = 100
CHECKPOINT_PATH = Path("checkpoints/latest.pt")


def initialize_agent(mode, epsilon):
    agent = DQNAgent(device=DEVICE)
    if mode == "resume":
        agent.load(CHECKPOINT_PATH, resume=True)

    elif mode == "warm":
        agent.load(CHECKPOINT_PATH, resume=False, epsilon=epsilon)

    elif mode != "cold":
        raise ValueError("Invalid training mode")
    return agent


def select_opponent_action(board, opponent):

    if opponent == "random":
        return random_opponent(board)

    elif opponent == "heuristic":
        raise NotImplementedError("Not implemented yet!")

    elif opponent == "greedy":
        return greedy_opponent(board)

    elif opponent == "minimax":
        return minimax_opponent(board, depth=2)

    elif opponent == "neural":
        raise NotImplementedError("Not implemented yet!")

    else:
        raise ValueError("Invalid opponent")


def train_episode(env, agent, opponent, reward_scale: float=1.0):
    state = env.reset()
    done = False

    total_reward = 0
    losses = []
    n_moves = 0

    while not done:
        # 1: White - agent's action
        action_mask = env.get_action_mask()

        action_idx = agent.select_action(state, action_mask)
        action = decode_action(action_idx)

        next_state, reward, done = env.step(action)
        n_moves += 1

        # 2: Black - opponent
        if not done:
            opponent_action = select_opponent_action(env.board, opponent)
            next_state, opponent_reward, done = env.step(opponent_action)

            reward += opponent_reward
            n_moves += 1

        # 3: next action mask
        if done:
            next_action_mask = np.zeros_like(action_mask)
        else :
            next_action_mask = env.get_action_mask()

        # 4: store experience
        agent.replay_buffer.push(
            state,
            action_idx,
            reward * reward_scale,
            next_state,
            done,
            next_action_mask
        )

        # 5: train model
        loss = agent.train_step()

        if loss is not None:
            losses.append(loss)

        # 6: update current state
        state = next_state
        total_reward += reward

    # 7: reduce exploration
    if losses:
        agent.decay_epsilon()

    return {
        "reward": total_reward,
        "loss": np.mean(losses) if losses else None,
        "result": env.board.result(),
        "n_moves": n_moves,
        "epsilon": agent.epsilon
    }


def train_dqn(args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    env = ChessEnv()
    agent = initialize_agent(args.mode, args.epsilon)

    recent_results = deque(maxlen=50)

    print(f"Device : {DEVICE}")
    print(f"Training mode: {args.mode}")
    print(f"Opponent: {args.opponent}")

    for episode in range(1, args.episodes + 1):
        metrics = train_episode(env, agent, args.opponent, args.reward_scale)
        recent_results.append(metrics["result"])

        win_rate = recent_results.count("1-0") / len(recent_results)
        draw_rate = recent_results.count("1/2-1/2") / len(recent_results)
        loss_rate = recent_results.count("0-1") / len(recent_results)

        loss_str = (
            f"{metrics['loss']:.4f}"
            if metrics["loss"] is not None
            else "N/A"
        )

        print(
            f"Episode: {episode}/{args.episodes} | "
            f"Result: {metrics['result']} | "
            f"Reward: {metrics['reward']:.2f} | "
            f"Loss: {loss_str} | "
            f"Moves: {metrics['n_moves']} | "
            f"Epsilon: {agent.epsilon:.4f} | "
            f"Win rate: {win_rate:.2%} | "
            f"Draw rate: {draw_rate:.2%} | "
            f"Loss rate: {loss_rate:.2%}"
        )

        # save checkpoint
        if episode % SAVE_FREQ == 0:
            agent.save(CHECKPOINT_PATH)
            agent.save(CHECKPOINT_PATH.parent / f"model_{episode}.pt")
            print(f"Checkpoint saved at episode {episode}.")

    # final checkpoint
    agent.save(CHECKPOINT_PATH)
    print("Training completed.")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    # Keep the original flags usable without a subcommand.
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["dqn", *argv]

    parser = argparse.ArgumentParser(description="Train a chess agent or value model.")
    commands = parser.add_subparsers(dest="command", required=True)

    dqn = commands.add_parser("dqn", help="Train the action-value DQN")
    dqn.add_argument(
        "--opponent",
        choices=["random", "heuristic", "greedy", "minimax", "neural"],
        default="random",
    )
    dqn.add_argument("--mode", choices=["cold", "resume", "warm"], default="cold")
    dqn.add_argument("--episodes", type=int, default=2000)
    dqn.add_argument("--epsilon", type=float, default=0.3)
    dqn.add_argument(
        "--reward-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to rewards stored in replay",
    )

    pretrain = commands.add_parser("pretrain-value", help="Fit the canonical value CNN to material")
    pretrain.add_argument("--output", type=Path, default=Path("value_material_canonical.pt"))

    td_leaf = commands.add_parser("td-leaf", help="Train a pretrained value CNN with self-play")
    td_leaf.add_argument("--from-material", type=Path, required=True)
    td_leaf.add_argument("--output", type=Path, default=Path("value_td_leaf_canonical.pt"))
    td_leaf.add_argument("--depth", type=int, default=2)
    td_leaf.add_argument("--iterations", type=int, default=50)
    td_leaf.add_argument("--workers", type=int, default=1)
    pretrain.add_argument("--architecture", choices=VALUE_MODELS, default="cnn")
    td_leaf.add_argument("--architecture", choices=VALUE_MODELS)

    args = parser.parse_args(argv)
    if args.command == "dqn":
        train_dqn(args)
    elif args.command == "pretrain-value":
        run_pretraining(args.output, architecture=args.architecture)
    else:
        try:
            run_td_leaf(
                args.from_material,
                args.output,
                depth=args.depth,
                iterations=args.iterations,
                workers=args.workers,
                architecture=args.architecture,
            )
        except ValueError as exc:
            td_leaf.error(str(exc))


if __name__ == "__main__":
    main()
