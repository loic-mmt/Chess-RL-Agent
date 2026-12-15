import argparse
import random
from collections import Counter
from functools import partial
from itertools import combinations
from pathlib import Path

import chess
import torch
from tqdm import tqdm

from actions import decode_action
from agent import DQNAgent
from environment import encode_action_mask, encode_board
from model import VALUE_MODELS, evaluate_white_value, build_value_model
from opponents import greedy_opponent, minimax_opponent, random_opponent
from search_engine import material_value, outcome_value, search
from train_value import sample_starts

OPPONENTS = {"random": random_opponent, "greedy": greedy_opponent}
RESULT_LABELS = {1.0: "win", 0.0: "draw", -1.0: "loss", None: "unfinished"}
SHORT_OPENINGS = (
    ("Espagnole", "e4 e5 Nf3 Nc6 Bb5 a6"),
    ("Italienne", "e4 e5 Nf3 Nc6 Bc4 Bc5"),
    ("Sicilienne", "e4 c5 Nf3 d6 d4 cxd4"),
    ("Française", "e4 e6 d4 d5 Nc3 Nf6"),
    ("Caro-Kann", "e4 c6 d4 d5 Nc3 dxe4"),
    ("Gambit dame refusé", "d4 d5 c4 e6 Nc3 Nf6"),
    ("Est-indienne", "d4 Nf6 c4 g6 Nc3 Bg7"),
    ("Anglaise", "c4 e5 Nc3 Nf6 g3 d5"),
)


def match_starts(args, rng):
    starts = [("Position initiale", chess.Board()) for _ in range(args.starts)]
    if args.short_openings == "yes":
        for name, line in rng.sample(SHORT_OPENINGS, args.n_openings):
            board = chess.Board()
            for san in line.split():
                board.push_san(san)
            starts.append((name, board))
    return starts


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
    plies = 0

    while (max_plies is None or plies < max_plies) and not board.is_game_over():
        choose_move = white if board.turn == chess.WHITE else black
        board.push(choose_move(board))
        plies += 1

    return board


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

    for game in tqdm(range(args.games)):
        game_seed = seed + game
        if opponent == "minimax":
            black = partial(minimax_opponent, depth=args.depth)
        else:
            black = partial(OPPONENTS[opponent], rng=random.Random(game_seed))

        final_board = play_game(start, white, black, args.max_plies)
        result = outcome_value(final_board)
        counts[result] += 1
        tqdm.write(f"Game {game + 1}/{args.games} | Seed {game_seed} | {RESULT_LABELS[result]}")

    print(
        f"{args.agent} vs {opponent} | {counts[1.0]} wins | {counts[0.0]} draws | "
        f"{counts[-1.0]} losses | {counts[None]} unfinished"
    )


def evaluate_round_robin(args):
    checkpoints = args.match if args.match is not None else args.compare
    if checkpoints is not None:
        first, second = checkpoints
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
    rng = random.Random(seed)
    if args.match is not None:
        starts = match_starts(args, rng)
    else:
        starts = [("", board) for board in sample_starts(args.starts, rng)]

    for first, second in combinations(players, 2):
        wins_by_color = Counter()
        draws = unfinished = 0
        details = []
        games = (
            (name, start, white, black)
            for name, start in starts
            for white, black in ((first, second), (second, first))
        )

        for number, (name, start, white, black) in enumerate(
            tqdm(games, total=2 * len(starts), unit="partie", miniters=1, mininterval=0),
            start=1,
        ):
            final_board = play_game(start, players[white], players[black], args.max_plies)
            outcome = final_board.outcome()
            winner = None
            reward_a = 0

            if outcome is None:
                unfinished += 1
            elif outcome.winner is None:
                draws += 1
            else:
                winner = white if outcome.winner == chess.WHITE else black
                wins_by_color[winner, outcome.winner] += 1
                reward_a = 1 if winner == first else -1

            if args.match is not None:
                plies = final_board.ply() - start.ply()
                prefix = (
                    f"Partie {number} | {name} | Blancs {white} | Noirs {black} | "
                    f"{plies} demi-coups"
                )
                if outcome is None:
                    details.append(f"{prefix} | * | plafond atteint | reward A/B —")
                else:
                    reason = outcome.termination.name.lower().replace("_", " ")
                    details.append(
                        f"{prefix} | {outcome.result()} | {winner or 'nulle'} | "
                        f"{reason} | reward A/B {reward_a:+d}/{-reward_a:+d}"
                    )

        for detail in details:
            print(detail)

        for player in (first, second):
            print(
                f"{player} | Victoires avec les Blancs = {wins_by_color[player, chess.WHITE]} | "
                f"Victoires avec les Noirs = {wins_by_color[player, chess.BLACK]}"
            )

        first_wins = wins_by_color[first, chess.WHITE] + wins_by_color[first, chess.BLACK]
        second_wins = wins_by_color[second, chess.WHITE] + wins_by_color[second, chess.BLACK]
        print(
            f"{first} vs {second} | "
            f"{first_wins}–{second_wins} wins | "
            f"{draws} draws | {unfinished} unfinished",
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate saved chess agents.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--agent", choices=["dqn", "td-leaf", "material"],
        help="White player. Omit for the canonical value round robin.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for dqn or td-leaf")
    parser.add_argument("--opponent", choices=[*OPPONENTS, "minimax"], help="Black player (default: random)")
    parser.add_argument("--games", type=int, default=10, help="Games in an opponent match")
    parser.add_argument("--seed", type=int, help="First game seed, or starting-position seed for the round robin")
    parser.add_argument("--depth", type=int, default=2, help="Search depth in plies")
    parser.add_argument(
        "--starts", type=int,
        help="Starting positions (default: 4), or initial-position pairs in --match (default: 1)",
    )
    parser.add_argument(
        "--max-plies", type=int, help="Ply cap (default: unlimited in --match, 160 otherwise)",
    )
    modes.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="Compare from random positions")
    modes.add_argument("--match", nargs=2, type=Path, metavar=("A", "B"), help="Play full games with swapped colors")
    parser.add_argument("--short-openings", choices=("yes", "no"), help="Include short openings in --match")
    parser.add_argument("--n-openings", type=int, help="Number of short openings (default: 4 when enabled)")
    args = parser.parse_args(argv)

    if min(args.depth, args.games) < 1:
        parser.error("depth and games must be positive")
    if args.max_plies is not None and args.max_plies < 1:
        parser.error("--max-plies must be positive")

    if args.match is None:
        if args.short_openings is not None or args.n_openings is not None:
            parser.error("--short-openings and --n-openings require --match")
        if args.starts is None:
            args.starts = 4
        if args.starts < 1:
            parser.error("--starts must be positive")
        if args.max_plies is None:
            args.max_plies = 160
    else:
        if args.starts is None:
            args.starts = 1
        if args.starts < 0:
            parser.error("--starts must be zero or positive in --match")
        if args.short_openings == "yes":
            if args.n_openings is None:
                args.n_openings = 4
            if not 1 <= args.n_openings <= len(SHORT_OPENINGS):
                parser.error(f"--n-openings must be between 1 and {len(SHORT_OPENINGS)}")
        elif args.n_openings is not None:
            parser.error("--n-openings requires --short-openings yes")
        elif args.starts == 0:
            parser.error("Choose at least one starting position or short opening")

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
