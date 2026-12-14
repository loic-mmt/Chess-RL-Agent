import torch.nn as nn
import torch

from actions import N_ACTIONS
from environment import encode_canonical_board, side_to_move_sign


class ChessCNN(nn.Module):
    def __init__(self, output_size=N_ACTIONS, *, dense_width=256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(20, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, dense_width),
            nn.ReLU(),
            nn.Linear(dense_width, output_size),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


class ChessValueCNN(nn.Module):
    def __init__(self, *, dense_width=128):
        super().__init__()
        self.cnn = ChessCNN(output_size=1, dense_width=dense_width)

    def forward(self, x):
        return 0.999 * self.cnn(x).squeeze(-1).tanh()


@torch.inference_mode()
def evaluate_white_value(model, board):
    x = torch.from_numpy(encode_canonical_board(board)).unsqueeze(0)
    return side_to_move_sign(board) * model(x).item()

def _build_square_adjency() -> torch.Tensor:
  """Return [relation, receiving square, sending square] weights."""
  squares = torch.arange(64)
  rows, files = squares // 8, squares % 8
  row_delta = (rows[:, None] - rows[None, :]).abs()
  file_delta = (files[:, None] - files[None, :]).abs()

  adjacency = torch.stack(
      [
          (row_delta == 0) & (file_delta > 0), # same rank
          (file_delta == 0) & (row_delta > 0), # same file
          (row_delta == file_delta) & (row_delta > 0), # diagonal
          row_delta * file_delta == 2, # knight jump
      ]
  ).float()

  neighbor_counts = adjacency.sum(dim=-1, keepdim=True)
  return adjacency / neighbor_counts.clamp_min(1)


class _GraphTransformerBlock(nn.Module):
    def __init__(self, width: int, num_heads: int, num_relations: int):
        super().__init__()
        self.graph_norm = nn.LayerNorm(width)
        self.relation_projections = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in range(num_relations)
        )
        self.transformer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

    def forward(self, tokens: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # [batch, relation, receiving square, width]
        neighbors = torch.einsum("rij,bjd->brid", adjacency, self.graph_norm(tokens))
        messages = sum(
            projection(neighbors[:, relation])
            for relation, projection in enumerate(self.relation_projections)
        )
        return self.transformer(tokens + messages)


class ChessGraphTransformer(nn.Module):
    """Encode [B, 20, 8, 8] board planes into [B, 64, width] square tokens."""
    def __init__(self, width: int = 64, num_heads: int = 4, num_blocks: int = 2):
        super().__init__()
        adjacency = _build_square_adjency()
        self.register_buffer("adjacency", adjacency, persistent=False)

        self.input_projection = nn.Linear(20, width)
        self.square_embedding = nn.Parameter(torch.empty(64, width))
        nn.init.normal_(self.square_embedding, std = 0.02)

        self.blocks = nn.ModuleList(
            _GraphTransformerBlock(width, num_heads, adjacency.shape[0])
            for _ in range(num_blocks)
        )
        self.output_norm = nn.LayerNorm(width)

    def forward(self, boards: torch.Tensor)-> torch.Tensor:
        # Flatten in encode_board() order, from a8 through h1.
        square_features = boards.flatten(2).transpose(1, 2)
        tokens = self.input_projection(square_features) + self.square_embedding

        for block in self.blocks:
            tokens = block(tokens, self.adjacency)

        return self.output_norm(tokens)


class ChessValueGraphTransformer(nn.Module):
    """Match ChessValueCNN's [B] output and White-relative value convention."""

    def __init__(self, width: int = 64, num_heads: int = 4, num_blocks: int = 2):
        super().__init__()
        self.backbone = ChessGraphTransformer(width, num_heads, num_blocks)
        self.value_head = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(boards)
        pooled = tokens.mean(dim=1)
        return 0.999 * self.value_head(pooled).squeeze(-1).tanh()


VALUE_MODELS = {
    "cnn": ChessValueCNN,
    "graph-transformer": ChessValueGraphTransformer
}

def build_value_model(architecture = None, *, weights = None):
    if weights is None:
        return VALUE_MODELS[architecture or "cnn"]()

    if "cnn.fc.1.weight" in weights:
        saved_architecture = "cnn"
        model_args = {"dense_width": weights["cnn.fc.1.weight"].shape[0]}
    elif "backbone.input_projection.weight" in weights:
        saved_architecture = "graph-transformer"
        model_args = {}
    else:
        raise ValueError("Unrecognised value-model checkpoint")

    if architecture is not None and architecture != saved_architecture:
        raise ValueError(
            f"Checkpoint is {saved_architecture}, "
            f"but --architecture is {architecture}"
        )
    model = VALUE_MODELS[saved_architecture](**model_args)
    model.load_state_dict(weights)
    return model