import random

import chess
import numpy as np
import torch
import torch.nn.functional as F
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from itertools import repeat
from multiprocessing import get_context

from tqdm import tqdm

from environment import encode_canonical_board, side_to_move_sign
from model import ChessValueCNN, evaluate_white_value, build_value_model
from search_engine import material_value, outcome_value, search


def sample_starts(count, rng):
    starts = []

    while len(starts) < count:
        board = chess.Board()
        for _ in range(rng.randint(6, 100)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))

        if not board.is_game_over():
            starts.append(board)

    return starts


def fit(model, optimizer, examples, rng):
    model.train()
    rng.shuffle(examples)
    total_loss = 0.0

    for start in range(0, len(examples), 64):
        states, targets = zip(*examples[start:start + 64])
        x = torch.from_numpy(np.stack(states))
        y = torch.tensor(targets, dtype=torch.float32)

        loss = F.smooth_l1_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(targets)

    return total_loss / len(examples) if examples else None


@torch.inference_mode()
def material_metrics(model, states, targets):
    model.eval()
    predictions = torch.cat([model(batch) for batch in states.split(64)])

    mae = (predictions - targets).abs().mean().item()

    # targets are material balance devided by 110
    clear = targets.abs() >= 3 / 110
    correct = predictions[clear].sign() == targets[clear].sign()
    accuracy = correct.float().mean().item()

    return mae, accuracy


def material_example(board):
    return(encode_canonical_board(board), side_to_move_sign(board) * material_value(board))

@torch.no_grad()
def collect(model, start, depth=2, plies=4, trace_decay=0.0):
    """
    The backward loop is the learning rule.
    With trace_decay=0.0, each leaf learns from the very next search score.
    With 0.7, it also learns from later scores.
    A rollout that reaches its ply limit uses one extra search for its final target.
    A game that actually ends uses the exact outcome. Terminal leaves already have exact scores, so they supply targets without becoming CNN training inputs.
    Return the examples and the White-relative outcome, or None for a capped rollout.
    """
    def evaluate(board):
        return evaluate_white_value(model, board)

    board = start.copy(stack=True)
    observations = []

    for _ in range(plies):
        move, score, leaf = search(board, depth, evaluate)
        state = None if leaf.is_game_over() else encode_canonical_board(leaf)
        observations.append((state, score, side_to_move_sign(leaf)))

        board.push(move)
        end = outcome_value(board)
        if end is not None:
            target = end
            break
    else:
        end = None
        _, target, _ = search(board, depth, evaluate)

    examples = []
    for state, score, leaf_sign in reversed(observations):
        if state is not None:
            examples.append((state, leaf_sign * target))
        target = (1 - trace_decay) * score + trace_decay * target

    return examples, end


def init_rollout_worker():
    # give each worker one pytorch thread so tha processes can share the CPU
    torch.set_num_threads(1)


def collect_worker(board, snapshot, depth):
    weights = torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True)
    model = build_value_model(weights=weights)
    model.eval()
    return collect(model, board, depth=depth, trace_decay=0.0)


def train_td_leaf(model, optimizer, rng, *, output, depth, iterations, workers: int =1):
    starts = sample_starts(256, random.Random(4))
    pool_context = (
        ProcessPoolExecutor(
            max_workers=min(workers, 8),
            mp_context=get_context("spawn"),
            initializer=init_rollout_worker,
        )
        if workers > 1
        else nullcontext()
    )

    # reuse the same process for the whole run
    with pool_context as pool, tqdm(
        range(1, iterations + 1), desc="TD-Leaf", unit="iter", miniters=1, mininterval=0,
    ) as progress:
        for iteration in progress:
            model.eval()
            boards = rng.sample(starts, 8)

            if pool is None:
                batches = (
                    collect(model, board, depth=depth, trace_decay=0.0)
                    for board in boards
                )
            else:
                # All rollouts in this iteration see the same weights.
                buffer = BytesIO()
                torch.save(model.state_dict(), buffer)
                batches = pool.map(
                    collect_worker, boards, repeat(buffer.getvalue()), repeat(depth)
                )

            # map returns the batches in board order. Finish collecting
            # all of them before changing the model.
            rollouts = list(batches)
            examples = [example for batch, _ in rollouts for example in batch]
            loss = fit(model, optimizer, examples, rng)

            rewards = [result for _, result in rollouts if result is not None]
            reward = f"{sum(rewards) / len(rewards):+.3f}" if rewards else "N/A"
            abs_target = (
                f"{sum(abs(target) for _, target in examples) / len(examples):.3f}"
                if examples else "N/A"
            )
            progress.set_postfix(
                examples=len(examples),
                loss=f"{loss:.5f}" if loss is not None else "N/A",
                finished=f"{len(rewards)}/{len(rollouts)}",
                reward_white=reward,
                mean_abs_target=abs_target,
                refresh=False,
            )
            if iteration // 5:
                torch.save(model.state_dict(), output)

    torch.save(model.state_dict(), output)
    print(f"Saved {output}")


def initialize_value_training(architecture=None, *, weights=None):
    rng = random.Random(1)
    torch.manual_seed(1)
    torch.set_num_threads(4)
    model = build_value_model(architecture, weights=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    return model, optimizer, rng


def run_td_leaf(checkpoint, output, *, depth, iterations, workers: int = 1, architecture = None):
    if workers < 1:
        raise ValueError("Workers must be positive")
    if checkpoint.resolve() == output.resolve():
        raise ValueError("Choose a TD-Leaf output different from the starting checkpoint")
    if min(depth, iterations) < 1:
        raise ValueError("TD depth and iterations must be positive")

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, optimizer, rng = initialize_value_training(
        architecture, weights=weights
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {checkpoint}. Starting TD-Leaf.", flush=True)
    train_td_leaf(model, optimizer, rng, output=output, depth=depth, iterations=iterations, workers=workers)


def run_pretraining(output, *, architecture="cnn"):
    model, optimizer, rng = initialize_value_training(architecture)
    output.parent.mkdir(parents=True, exist_ok=True)
    starts = sample_starts(4096, rng)
    material_examples = [material_example(board) for board in starts]

    # A color-swapped training position would have the same canonical board.
    training_positions = {board.epd() for board in starts}
    validation_boards = [
        board
        for board in sample_starts(512, random.Random(3))
        if board.epd() not in training_positions
        and board.mirror().epd() not in training_positions
    ]
    validation_examples = [material_example(board) for board in validation_boards]
    states, targets = zip(*validation_examples)
    validation_states = torch.from_numpy(np.stack(states))
    validation_targets = torch.tensor(targets, dtype=torch.float32)

    zero_mae = validation_targets.abs().mean().item()
    print(f"Validation examples: {len(validation_examples)}")
    print(f"Always-zero baseline MAE: {zero_mae:.5f}")

    best_mae = float("inf")
    for epoch in range(1, 31):
        fit(model, optimizer, material_examples, rng)
        mae, accuracy = material_metrics(
            model, validation_states, validation_targets
        )
        print(f"Epoch {epoch:2d} | Val MAE: {mae:.5f} | Sign: {accuracy:.1%}")

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), output)

    print(f"Best validation MAE: {best_mae:.5f} | Saved: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the canonical value CNN.")
    parser.add_argument("--pretrain-only", action="store_true")
    parser.add_argument("--material-out", type=Path, default=Path("value_material.pt"))
    parser.add_argument("--from-material", type=Path)
    parser.add_argument("--td-out", type=Path, default=Path("value_td_leaf.pt"))
    parser.add_argument("--td-depth", type=int, default=2)
    parser.add_argument("--td-iterations", type=int, default=50)
    args = parser.parse_args(argv)

    if args.from_material is None:
        run_pretraining(args.material_out)
        return

    if args.pretrain_only:
        parser.error("--from-material and --pretrain-only are separate modes")
    try:
        run_td_leaf(
            args.from_material, args.td_out, depth=args.td_depth, iterations=args.td_iterations
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
