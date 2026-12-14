import chess
from environment import material_balance

def material_value(board):
    return material_balance(board) / 110.0


def outcome_value(board):
    outcome = board.outcome()
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def _best_line(board, depth, evaluate, alpha, beta):
    # a mate or a draw at the depth limit still gets its exact game score
    result = outcome_value(board)
    if result is not None:
        return result, ()
    if depth == 0:
        return evaluate(board), ()

    maximizing = board.turn == chess.WHITE
    best_score = -float("inf") if maximizing else float("inf")
    best_line = ()

    for move in list(board.legal_moves):
        board.push(move)
        try:
            score, continuation = _best_line(board, depth - 1, evaluate, alpha, beta)
        finally:
            # restore the board before trying the next candidate
            board.pop()

        # keep the first move on a tie, same as minimax
        better = score > best_score if maximizing else score < best_score
        if not best_line or better :
            best_score = score
            best_line = (move, *continuation)

        # scores are white-positive, white raises its lower bound, alpha
        # black lowers the upper bound it needs to allow, beta
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

        # If the bounds meet, the remaining moves in this branch
        # cannot beat an alternative the search has already found.
        if alpha >= beta:
            break

    return best_score, best_line


def search(board, depth=2, evaluate=material_value):
    if depth < 1:
        raise ValueError("Search depth must be at least one ply")

    # At the root, neither side has established a bound yet.
    score, line = _best_line(board, depth, evaluate, -float("inf"), float("inf"))
    if not line:
        raise ValueError("Cannot choose a move after the game is over")

    leaf = board.copy(stack=True)
    for move in line:
        leaf.push(move)

    return line[0], score, leaf


def minimax(board, depth=2):
    move, _, _ = search(board, depth)
    return move


