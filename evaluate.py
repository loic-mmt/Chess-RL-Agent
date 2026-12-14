import argparse
import random
from collections import Counter
from functools import partial
from itertools import combinations
from pathlib import Path

import chess
import torch

from actions import decode_action
from agent import DQNAgent
from environment import encode_action_mask, encode_board
from model import VALUE_MODELS, evaluate_white_value, build_value_model
from opponents import greedy_opponent, minimax_opponent, random_opponent
from search_engine import material_value, outcome_value, search
from train_value import sample_starts

OPPONENTS = {"random": random_opponent, "greedy": greedy_opponent}
RESULT_LABELS = {1.0: "win", 0.0: "draw", -1.0: "loss", None: "unfinished"}


def load_evaluator(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = build_value_model(weights=weights)
    model.eval()
    return partial(evaluate_white_value, model)


def load_dqn_player(path):
    agent = DQNAgent(device="cpu")
    agent.load(path, resume=False)
    agent.epsilon = 0.0
    agent.model.eval()

    def choose_move(board):
        action = agent.select_action(encode_board(board), encode_action_mask(board.legal_moves))
        return decode_action(action)

    return choose_move


def search_player(evaluate, depth):
    def choose_move(board):
        move, _, _ = search(board, depth=depth, evaluate=evaluate)
        return move

    return choose_move


@torch.inference_mode()
def play_game(start, white, black, max_plies):
    board = start.copy(stack=True)

    for _ in range(max_plies):
        result = outcome_value(board)
        if result is not None:
            return result

        choose_move = white if board.turn == chess.WHITE else black
        board.push(choose_move(board))

    return outcome_value(board)


def evaluate_opponent(args):
    if args.agent == "dqn":
        white = load_dqn_player(args.checkpoint)
    elif args.agent == "td-leaf":
        white = search_player(load_evaluator(args.checkpoint), args.depth)
    else:
        white = search_player(material_value, args.depth)

    opponent = args.opponent or "random"
    seed = args.seed if args.seed is not None else 10_000
    start = chess.Board()
    counts = Counter()

    for game in range(args.games):
        game_seed = seed + game
        if opponent == "minimax":
            black = partial(minimax_opponent, depth=args.depth)
        else:
            black = partial(OPPONENTS[opponent], rng=random.Random(game_seed))

        result = play_game(start, white, black, args.max_plies)
        counts[result] += 1
        print(f"Game {game + 1}/{args.games} | Seed {game_seed} | {RESULT_LABELS[result]}", flush=True)

    print(
        f"{args.agent} vs {opponent} | {counts[1.0]} wins | {counts[0.0]} draws | "
        f"{counts[-1.0]} losses | {counts[None]} unfinished"
    )


def evaluate_round_robin(args):
    if args.compare is not None:
        first, second = args.compare
        players = {
            f"A ({first})": search_player(load_evaluator(first), args.depth),
            f"B ({second})": search_player(load_evaluator(second), args.depth),
        }
    else:
        players = {
            "material": search_player(material_value, args.depth),
            "value_material": search_player(load_evaluator("value_material_canonical.pt"), args.depth),
            "value_td_leaf": search_player(load_evaluator("value_td_leaf_canonical.pt"), args.depth),
        }
    seed = args.seed if args.seed is not None else 2
    starts = sample_starts(args.starts, random.Random(seed))

    for first, second in combinations(players, 2):
        wins = Counter()
        draws = unfinished = 0

        for start in starts:
            for white, black in ((first, second), (second, first)):
                result = play_game(start, players[white], players[black], args.max_plies)

                if result is None:
                    unfinished += 1
                elif result == 0:
                    draws += 1
                else:
                    winner = white if result > 0 else black
                    wins[winner] += 1

        print(
            f"{first} vs {second} | "
            f"{wins[first]}–{wins[second]} wins | "
            f"{draws} draws | {unfinished} unfinished",
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a saved chess agent as White.")
    parser.add_argument(
        "--agent", choices=["dqn", "td-leaf", "material"],
        help="White player. Omit for the canonical value round robin.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for dqn or td-leaf")
    parser.add_argument("--opponent", choices=[*OPPONENTS, "minimax"], help="Black player (default: random)")
    parser.add_argument("--games", type=int, default=10, help="Games in an opponent match")
    parser.add_argument("--seed", type=int, help="First game seed, or starting-position seed for the round robin")
    parser.add_argument("--depth", type=int, default=2, help="Search depth in plies")
    parser.add_argument("--starts", type=int, default=4, help="Starting positions for the round robin")
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    args = parser.parse_args(argv)

    if args.compare is not None and args.agent is not None:
        parser.error("--compare and --agent are separate modes")
    if min(args.depth, args.starts, args.games, args.max_plies) < 1:
        parser.error("depth, starts, games, and max-plies must be positive")
    if args.agent in ("dqn", "td-leaf") and args.checkpoint is None:
        parser.error(f"--checkpoint is required for --agent {args.agent}")
    if args.agent not in ("dqn", "td-leaf") and args.checkpoint is not None:
        parser.error("--checkpoint requires --agent dqn or --agent td-leaf")
    if args.agent is None and args.opponent is not None:
        parser.error("--opponent requires --agent")

    torch.set_num_threads(1)
    if args.agent is None:
        evaluate_round_robin(args)
    else:
        evaluate_opponent(args)


if __name__ == "__main__":
    main()
