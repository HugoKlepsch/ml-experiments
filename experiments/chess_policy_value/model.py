"""The network: a ResNet trunk shared by a policy head and a value head.

    stored position (squares, meta, rule50)
      -> 19 planes of 8x8          to_planes(), done on the GPU
      -> stem conv + N residual blocks of C channels
      -> policy head: 1x1 conv to 32 channels -> linear -> NUM_MOVES logits
      -> value head:  1x1 conv to 32 channels -> linear -> 128 -> linear -> 3 logits
                      (win, draw, loss for the side to move)

The board is an 8x8 image with one channel per kind of piece, so the trunk is
built from the same 3x3 convolutions as an image backbone. With the default 10
blocks of 128 channels the trunk has about 3M parameters; the policy head's
linear layer adds another 8.5M, because it connects every one of 32 x 64
features to every one of 4,168 moves. That layer is a small share of the
compute, though: the convolutions run at all 64 squares.
"""

import os

import torch
import torch.nn.functional as F
from torch import nn

from .encoding import NUM_MOVES, NUM_PIECE_CODES

NUM_PLANES = 12 + 4 + 1 + 1 + 1  # pieces, castling rights, en passant, rule50, ones


def to_planes(squares: torch.Tensor, meta: torch.Tensor, rule50: torch.Tensor) -> torch.Tensor:
    """(B, 64) uint8, (B,) uint8, (B,) uint8 -> (B, NUM_PLANES, 8, 8) float.

    Planes 0-11: one per piece code 1-12 (mine, then theirs), 1 where it stands.
    Planes 12-15: castling rights, all ones or all zeros.
    Plane 16: 1 on the en passant target square, if any.
    Plane 17: rule50 / 100 everywhere.
    Plane 18: all ones, so convolutions can tell the board edge from empty squares.
    """
    batch = squares.shape[0]
    pieces = F.one_hot(squares.long(), NUM_PIECE_CODES)[..., 1:]  # (B, 64, 12)
    pieces = pieces.permute(0, 2, 1).float()  # (B, 12, 64)

    meta = meta.long()
    castling = torch.stack([(meta >> bit) & 1 for bit in range(4)], dim=1).float()  # (B, 4)
    castling = castling[:, :, None].expand(batch, 4, 64)

    ep_file = (meta >> 4) - 1  # -1 = none
    ep_square = 40 + ep_file.clamp(min=0)  # the square behind the pawn, on the 6th rank
    ep = F.one_hot(ep_square, 64).float() * (ep_file >= 0).float()[:, None]

    r50 = (rule50.float() / 100.0)[:, None].expand(batch, 64)
    ones = torch.ones(batch, 64, device=squares.device)
    planes = torch.cat([pieces, castling, ep[:, None], r50[:, None], ones[:, None]], dim=1)
    return planes.view(batch, NUM_PLANES, 8, 8)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class ChessNet(nn.Module):
    def __init__(self, blocks: int = 10, channels: int = 128):
        super().__init__()
        self.config = {"blocks": blocks, "channels": channels}
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU()
        )
        self.trunk = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.policy = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 64, NUM_MOVES),
        )
        self.value = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 64, 128), nn.ReLU(), nn.Linear(128, 3),
        )

    def forward(self, squares, meta, rule50):
        x = self.trunk(self.stem(to_planes(squares, meta, rule50)))
        return self.policy(x), self.value(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_model(model: ChessNet, path, **extra) -> None:
    """Weights plus what's needed to rebuild the network, written atomically."""
    tmp = f"{path}.tmp"
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, tmp)
    os.replace(tmp, path)


def load_model(path, device="cpu") -> tuple[ChessNet, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ChessNet(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
