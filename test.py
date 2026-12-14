import chess
from environment import encode_board

board = chess.Board()
assert encode_board(board).shape == (20, 8, 8)
assert encode_board(board)[12, 0, 0] == 1  # White to move

board.push_san("e4")
assert encode_board(board)[12, 0, 0] == 0  # Black to move