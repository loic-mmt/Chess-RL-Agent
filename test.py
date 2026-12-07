import chess
from opponents import greedy_opponent

board = chess.Board()
for move in ("f3", "e5", "g4"):
    board.push_san(move)

before = board.fen(), tuple(board.move_stack)
assert greedy_opponent(board) == chess.Move.from_uci("d8h4")
assert (board.fen(), tuple(board.move_stack)) == before