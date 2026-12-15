import unittest

import torch
import torch.nn.functional as F

from chess_policy_value.encoding import NUM_MOVES
from chess_policy_value.model import ChessNet
from chess_policy_value.train import losses, search_cross_entropy


def batch_with_targets(size=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    target_moves = torch.randint(0, NUM_MOVES, (size, 16), generator=g)
    shares = torch.zeros(size, 16)
    shares[:, :3] = torch.tensor([0.5, 0.25, 0.15])  # sums to 0.9: the rest went to moves not kept
    return {
        "squares": torch.randint(0, 13, (size, 64), generator=g).to(torch.uint8),
        "meta": torch.zeros(size, dtype=torch.uint8),
        "rule50": torch.zeros(size, dtype=torch.uint8),
        "move": target_moves[:, 0].clone(),
        "result": torch.randint(0, 3, (size,), generator=g),
        "target_moves": target_moves,
        "target_shares": shares.half(),
    }


class SearchLossTest(unittest.TestCase):
    def test_all_visits_on_one_move_is_ordinary_cross_entropy(self):
        batch = batch_with_targets()
        batch["target_shares"] = torch.zeros(6, 16).half()
        batch["target_shares"][:, 0] = 1
        logits = torch.randn(6, NUM_MOVES)
        torch.testing.assert_close(search_cross_entropy(logits, batch),
                                   F.cross_entropy(logits, batch["move"], reduction="none"))

    def test_shares_are_renormalized_over_the_moves_kept(self):
        batch = batch_with_targets()
        logits = torch.randn(6, NUM_MOVES)
        log_probs = F.log_softmax(logits, 1)
        kept = batch["target_shares"][:, :3].float()  # as stored, in float16
        w = kept / kept.sum(1, keepdim=True)
        expected = -(w * log_probs.gather(1, batch["target_moves"][:, :3])).sum(1)
        torch.testing.assert_close(search_cross_entropy(logits, batch), expected)

    def test_mix_weighs_the_two_targets(self):
        model = ChessNet(blocks=1, channels=8).eval()
        batch = batch_with_targets()
        batch["move"] = torch.randint(0, NUM_MOVES, (6,))
        with torch.no_grad():
            human, value, logits, _ = losses(model, batch)
            searched, _, _, _ = losses(model, batch, search_weight=1.0)
            mixed, value_mixed, _, _ = losses(model, batch, search_weight=0.3)
        torch.testing.assert_close(searched, search_cross_entropy(logits, batch))
        torch.testing.assert_close(mixed, 0.7 * human + 0.3 * searched)
        torch.testing.assert_close(value_mixed, value)


if __name__ == "__main__":
    unittest.main()
