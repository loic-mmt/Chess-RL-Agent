import random
import numpy as np
import torch
import argparse

from pathlib import Path
from collections import deque

from environment import ChessEnv
from agent import DQNAgent
from actions import decode_action

from opponents import (
    random_opponent,
    heuristic_opponent,
    greedy_opponent,
    minimax_opponent,
    neural_opponent,
)

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

SEED = 1
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--opponent",
    type=str,
    choices=["random", "heuristic", "greedy", "minimax", "neural"],
    default="random",
    help="Choose opponent difficulty level"
)
parser.add_argument("--mode", choices=["cold", "resume", "warm"], default="cold")
parser.add_argument("--episodes", type=int, default=2000)
parser.add_argument("--epsilon", type=float, default=0.3)
parser.add_argument("--reward-scale", type=float, default=1.0, help="Multiplier applied to rewards stored in replay")
args = parser.parse_args()

N_EPISODES = args.episodes
SAVE_FREQ = 100

# "cold", "resume" or "warm"
TRAIN_MODE = args.mode

CHECKPOINT_PATH = Path("checkpoints/latest.pt")
REANNEAL_EPSILON = args.epsilon


def initialize_agent():
    agent = DQNAgent(
        device=DEVICE,
    )
    if TRAIN_MODE == "resume":
        agent.load(CHECKPOINT_PATH, resume=True)

    elif TRAIN_MODE == "warm":
        agent.load(CHECKPOINT_PATH, resume=False, epsilon=REANNEAL_EPSILON)

    elif TRAIN_MODE != "cold":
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
        raise NotImplementedError("Not implemented yet!")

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


def train():
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    env = ChessEnv()
    agent = initialize_agent()

    recent_results = deque(maxlen=50)

    print(f"Device : {DEVICE}")
    print(f"Training mode: {TRAIN_MODE}")
    print(f"Opponent: {args.opponent}")

    for episode in range(1, N_EPISODES + 1):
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
            f"Episode: {episode}/{N_EPISODES} | "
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


if __name__ == "__main__":
    train()