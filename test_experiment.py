import unittest
import torch
from experiment import build, shift, symbols
from figures import responses


class VisionTests(unittest.TestCase):
    def test_dimensions_and_parameters(self):
        for i, expected in enumerate((38884, 2836, 2836)):
            model = build(i)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            self.assertEqual(tuple(model(symbols()).shape), (4, 4))

    def test_position_and_zero_fill(self):
        x = torch.zeros(2, 1, 20, 20)
        x[:, 0, 0, 0] = 1
        y = shift(x, torch.tensor([2, -1]), torch.tensor([3, 0]))
        self.assertEqual(y[0, 0, 2, 3], 1)
        self.assertEqual(y.sum(), 1)
        self.assertTrue(torch.equal(x, shift(x, 0, 0)))

    def test_edges(self):
        _, vertical, _, pooled = responses(symbols()[0, 0].numpy())
        self.assertGreater(vertical[10, 8], 0)
        self.assertLess(vertical[10, 11], 0)
        self.assertEqual(pooled.shape, (10, 10))
        self.assertTrue((pooled >= 0).all())
