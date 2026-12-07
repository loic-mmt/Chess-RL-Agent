import random
import chess
from environment import material_balance

def random_opponent(board):
    return random.choice(list(board.legal_moves))

def greedy_opponent(board):
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("No legal moves available.")

    perspective = 1 if board.turn == chess.WHITE else -1
    best_score = float("-inf")
    best_moves = []

    for move in legal_moves:
        board.push(move)
        try:
            if board.is_checkmate():
                score = float("inf")
            else:
                score = perspective * material_balance(board)
        finally:
            board.pop()

        if score > best_score:
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)

    return random.choice(best_moves)
    ...

def heuristic_opponent(board):
    ...

def minimax_opponent(board, depth=2):
    ...

def neural_opponent(board, model):
    ...