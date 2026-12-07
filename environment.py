import chess
import numpy as np

from actions import encode_action, N_ACTIONS

PIECE_VALUES = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 0,
    }

def material_balance(board):
        """Return White's material minus Black's material."""
        total = 0
        for piece in board.piece_map().values():
            value = PIECE_VALUES[piece.piece_type]
            total += value if piece.color == chess.WHITE else -value
        return total


class ChessEnv:

    def __init__(self):
        self.board = chess.Board()

        

    def reset(self):
        self.board.reset()
        return self.get_state()

    def get_state(self):

        state = np.zeros((20, 8, 8), dtype=np.float32)

        # 0-11 : Pieces
        for square, piece in self.board.piece_map().items():
            # inverse because numpy 0 is top left while piece_map start bottom left
            row = 7 - chess.square_rank(square) 
            col = chess.square_file(square)

            # 1, 2, 3, 4, 5, 6
            channel = piece.piece_type - 1
            # WHITE : 0 to 5
            # BLACK : 6 to 11
            if piece.color == chess.BLACK:
                channel += 6

            state[channel, row, col] = 1

        # 12: Side to move
        state[12, :, :] = int(self.board.turn)

        # 13-16: Castling rights
        state[13, :, : ] = int(self.board.has_kingside_castling_rights(chess.WHITE))
        state[14, :, : ] = int(self.board.has_queenside_castling_rights(chess.WHITE))
        state[15, :, : ] = int(self.board.has_kingside_castling_rights(chess.BLACK))
        state[16, :, : ] = int(self.board.has_queenside_castling_rights(chess.BLACK))

        # 17: En passant
        if self.board.has_legal_en_passant():
            square = self.board.ep_square
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            state[17, row, col] = 1

        # 18: Halfmove clock
        # divide by 150 to normalize big numbers
        state[18, :, :] = self.board.halfmove_clock / 150

        # 19: Position repetition
        repetitions = 1

        for count in range(2, 6):
            if self.board.is_repetition(count):
                repetitions = count
            else:
                break

        state[19, :, :] = repetitions / 5
        return state


    def get_legal_actions(self):
        return list(self.board.legal_moves)

    def get_material(self):
        return material_balance(self.board)

        # game init :            0
        # WHITE get a PAWN :    +1
        # BLACK get a BISHOP :  -2
        # WHITE get a ROOK :    +3


    

    def get_reward(self, previous_material):
        """Calculate the material variation"""
        # r_t = M(s_{t+1} - M(s_{t})
        reward = self.get_material() - previous_material
        outcome = self.board.outcome()

        if outcome is not None:
            if outcome.winner == chess.WHITE:
                reward += 100
            elif outcome.winner == chess.BLACK:
                reward -= 100
        return reward

    def render(self):
        print(self.board)

    def step(self, action):
        if self.board.is_game_over():
            raise ValueError("Game is already over.")
        if action not in self.board.legal_moves:
            raise ValueError("Illegal move")
    
        previous_material = self.get_material()

        self.board.push(action)
    
        reward = self.get_reward(previous_material)
        state = self.get_state()
        done = self.board.is_game_over()
        return state, reward, done

    def get_action_mask(self):
        mask = np.zeros(N_ACTIONS, dtype=bool)
        for action in self.get_legal_actions():
            idx = encode_action(action)
            mask[idx] = True

        return mask