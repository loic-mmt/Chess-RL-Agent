import chess

def build_action_space():
    actions = []

    # standard moves
    for from_square in chess.SQUARES:
        for to_square in chess.SQUARES:
            if from_square != to_square:
                move = chess.Move(from_square, to_square)
                actions.append(move)

    # promotions
    for from_rank, to_rank in [(6, 7), (1, 0)]: # 2 top lines, 2 bottom lines
        for from_file in range(8):              # iterate through cols
            for offset in [-1, 0, 1]:           # possible moves : left-cap, front, right-cap
                to_file = from_file + offset
                if 0 <= to_file < 8:            # stay in the board for corner PAWNS
                    # coordinates to square
                    from_square = chess.square(from_file, from_rank)
                    to_square = chess.square(to_file, to_rank)

                    for piece in [
                        chess.QUEEN,
                        chess.ROOK,
                        chess.BISHOP,
                        chess.KNIGHT
                    ]:
                        move = chess.Move(from_square, to_square, promotion=piece)
                        actions.append(move)

    return actions

ACTIONS = build_action_space()
ACTIONS_TO_IDX = {action: idx for idx, action in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)

def encode_action(action):
    return ACTIONS_TO_IDX[action]

def decode_action(idx):
    return ACTIONS[idx]