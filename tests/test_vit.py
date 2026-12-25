import pathlib
import tempfile
import unittest

import torch

import evaluate
import train
from vit import data, models

SMALL = dict(classes=4, image=16, patch=4, width=32, depth=2, heads=2)


def ramp(n=6, size=16):
    """Images whose every pixel holds its own position: value = row * size + column."""
    return torch.arange(size * size).float().view(1, 1, size, size).expand(n, 3, size, size).contiguous()


class Augmentation(unittest.TestCase):
    def test_crop_and_flip(self):
        x, g = ramp(64), torch.Generator().manual_seed(0)
        out = data.crop_and_flip(x, g, pad=2)
        self.assertEqual(out.shape, x.shape)
        across = (out[:, 0, 5, 6] - out[:, 0, 5, 5])                               # +1 in a plain image, -1 in a mirrored one
        self.assertEqual(sorted(set(across.tolist())), [-1.0, 1.0])
        self.assertTrue(0.3 < (across < 0).float().mean() < 0.7)
        self.assertTrue(torch.all(out[:, 0, 6, 5] - out[:, 0, 5, 5] == 16))        # rows are never mirrored
        shift = out[:, 0, 8, 8] - x[:, 0, 8, 8]
        self.assertGreater(len(set(shift.tolist())), 8)                            # many different shifts
        same = data.crop_and_flip(x, torch.Generator().manual_seed(1), pad=0)
        self.assertTrue(all(torch.equal(s, o) or torch.equal(s, o.flip(-1)) for s, o in zip(same, x)))

    def test_mixing(self):
        g = torch.Generator().manual_seed(0)
        x, labels = torch.randn(8, 3, 16, 16), torch.arange(8) % 4
        seen = set()
        for _ in range(20):
            mixed, target = data.mix(x, labels, 4, g)
            torch.testing.assert_close(target.sum(1), torch.ones(8))
            self.assertTrue(target.min() >= 0.1 / 4 - 1e-6)
            untouched = (mixed == x).float().mean().item()                            # cutmix leaves pixels outside its box alone
            seen.add("cutmix" if untouched > 0.02 else "mixup")
        self.assertEqual(seen, {"cutmix", "mixup"})
        flat = torch.arange(1.0, 9.0).view(8, 1, 1, 1).expand(8, 3, 16, 16).contiguous()    # image i is all (i + 1), and is class i
        for _ in range(10):                                                            # the labels are mixed exactly as the pixels are
            mixed, target = data.mix(flat, torch.arange(8), 8, g, smoothing=0.0)
            torch.testing.assert_close(target @ torch.arange(1.0, 9.0), mixed.mean((1, 2, 3)), atol=1e-4, rtol=0)
        plain = data.mix(x, labels, 4, g, smoothing=0.0)[1]
        self.assertTrue(torch.all((plain > 0).sum(1) <= 2))                        # at most two classes share an image

    def test_shuffling_keeps_every_tile(self):
        x, g = ramp(2), torch.Generator().manual_seed(0)
        out = data.shuffle_patches(x, 4, g)
        self.assertFalse(torch.equal(out, x))
        tiles = lambda t: sorted(t[0, 0].reshape(4, 4, 4, 4).permute(0, 2, 1, 3).reshape(16, 16).sum(1).tolist())      # noqa: E731
        self.assertEqual(tiles(out), tiles(x))
        self.assertTrue(torch.equal(data.shuffle_patches(x, 1, g), x))

    def test_dropping(self):
        x = torch.ones(10, 3, 64, 64)
        out = data.drop_patches(x, 0.25, torch.Generator().manual_seed(0))
        torch.testing.assert_close(out.mean((1, 2, 3)), torch.full((10,), 0.75))
        self.assertEqual(sorted(set(out[0, 0].reshape(8, 8, 8, 8).permute(0, 2, 1, 3).reshape(64, 64).mean(1).tolist())), [0.0, 1.0])   # whole tiles

    def test_normalise(self):
        grey = torch.full((2, 64, 64, 3), 128, dtype=torch.uint8)
        torch.testing.assert_close(data.normalise(grey)[0, :, 0, 0], (128 / 255 - torch.tensor(data.MEAN)) / torch.tensor(data.STD))


class Models(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(3, 3, 16, 16)

    def test_shapes_and_saving(self):
        for family, settings in (("vit", SMALL), ("vit", {**SMALL, "stem": "conv"}), ("vit", {**SMALL, "position": "sincos"}), ("resnet", dict(classes=4, widths=(8, 16, 16, 16)))):
            model = models.build(family, **settings).eval()
            out = model(self.x)
            self.assertEqual(out.shape, (3, 4))
            with tempfile.TemporaryDirectory() as folder:
                models.save(model, pathlib.Path(folder) / "m.pt", family)
                again = models.load(pathlib.Path(folder) / "m.pt")[0]
            torch.testing.assert_close(again(self.x), out)

    def test_without_positions_the_order_of_patches_is_invisible(self):
        g = torch.Generator().manual_seed(0)
        shuffled = data.shuffle_patches(self.x, 4, g)
        blind, sighted = models.ViT(**SMALL, position="none").eval(), models.ViT(**SMALL).eval()
        torch.testing.assert_close(blind(shuffled), blind(self.x), atol=1e-5, rtol=1e-4)
        self.assertGreater((sighted(shuffled) - sighted(self.x)).abs().max(), 1e-3)

    def test_attention_maps(self):
        maps = models.ViT(**SMALL).eval().attention_maps(self.x)
        self.assertEqual(maps.shape, (2, 3, 2, 16, 16))
        torch.testing.assert_close(maps.sum(-1), torch.ones(2, 3, 2, 16))

    def test_fixed_positions_are_all_different(self):
        codes = models.sincos(8, 32)
        self.assertEqual(codes.shape, (64, 32))
        self.assertGreater(torch.cdist(codes, codes).add(torch.eye(64) * 9).min(), 0.1)

    def test_stochastic_depth(self):
        block = models.Block(32, 2, 0.5)
        branch = torch.ones(2000, 4, 32)
        self.assertTrue(torch.equal(block.eval().skip(branch), branch))
        dropped = block.train().skip(branch)
        self.assertEqual(sorted(set(dropped[:, 0, 0].tolist())), [0.0, 2.0])         # whole images, scaled to keep the mean
        self.assertAlmostEqual(dropped.mean().item(), 1.0, delta=0.08)
        rates = [b.drop_path for b in models.ViT(**{**SMALL, "depth": 3}, drop_path=0.2).blocks]
        self.assertEqual(rates, [0.0, 0.1, 0.2])

    def test_learns_where_the_square_is(self):
        """Four classes: which quarter of the image holds a bright square. Position is all there is to go on."""
        def batch(n, g):
            labels = torch.randint(0, 4, (n,), generator=g)
            x = 0.1 * torch.randn(n, 3, 16, 16, generator=g)
            for i, c in enumerate(labels.tolist()):
                x[i, :, 2 + 8 * (c // 2):6 + 8 * (c // 2), 2 + 8 * (c % 2):6 + 8 * (c % 2)] += 2.0
            return x, labels
        found = {}
        for position in ("learned", "none"):
            torch.manual_seed(0)
            g = torch.Generator().manual_seed(0)
            model = models.ViT(**SMALL, position=position).train()
            optimiser = torch.optim.AdamW(model.parameters(), 3e-3)
            for _ in range(80):
                x, y = batch(32, g)
                loss = torch.nn.functional.cross_entropy(model(x), y)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            x, y = batch(200, g)
            found[position] = (model.eval()(x).argmax(1) == y).float().mean().item()
        self.assertGreater(found["learned"], 0.95)
        self.assertLess(found["none"], 0.45)                                          # without positions it can only guess


class Scoring(unittest.TestCase):
    def test_accuracy(self):
        class Stub(torch.nn.Module):
            def forward(self, x):                                                      # predicts each image's first pixel value
                return torch.nn.functional.one_hot(x[:, 0, 0, 0].round().long().clamp(0, 9), 10).float() + torch.linspace(0, 0.01, 10)
        images = torch.zeros(6, 64, 64, 3, dtype=torch.uint8)
        labels = torch.tensor([3, 3, 9, 0, 5, 9])
        stub = Stub()
        top1, top5 = train.accuracy(stub, images, labels, "cpu", change=lambda x: x * 0 + torch.tensor([3.0, 3, 9, 1, 2, 4]).view(6, 1, 1, 1))
        self.assertAlmostEqual(top1, 3 / 6)
        self.assertAlmostEqual(top5, 4 / 6)                                            # every top five holds classes 6 to 9: the last label, 9, counts

    def test_attention_distance(self):
        self_only = torch.eye(16).view(1, 1, 1, 16, 16)
        self.assertEqual(evaluate.attention_distance(self_only, 4, 8).item(), 0.0)
        right = torch.zeros(16, 16)
        right[torch.arange(16), (torch.arange(16) + 1).clamp(max=15)] = 1.0            # each token looks at the next one
        found = evaluate.attention_distance(right.view(1, 1, 1, 16, 16), 4, 8).item()
        expected = (12 * 8 + 3 * (8 * (1 + 9) ** 0.5) + 0) / 16                        # 12 look one patch right, 3 wrap to the next row
        self.assertAlmostEqual(found, expected, places=4)
        self.assertAlmostEqual(evaluate.uniform_distance(2, 8), (2 * 8 + 8 * 2 ** 0.5) / 4, places=4)

    def test_position_correlations(self):
        rows, cols = torch.meshgrid(torch.arange(4.0), torch.arange(4.0), indexing="ij")
        rows, cols = rows.reshape(-1), cols.reshape(-1)
        between = torch.hypot(rows[:, None] - rows[None], cols[:, None] - cols[None])
        found = evaluate.position_correlations(-between)                                # alike exactly as far as they are close
        self.assertAlmostEqual(found["distance_between_patches"], -1.0, places=6)
        from_centre = torch.hypot(rows - 1.5, cols - 1.5)
        found = evaluate.position_correlations(-(from_centre[:, None] - from_centre[None]).abs())
        self.assertAlmostEqual(found["difference_in_distance_from_centre"], -1.0, places=6)
        self.assertGreater(found["distance_between_patches"], -0.9)                     # opposite corners are alike here, far apart there

    def test_every_run_can_be_built(self):
        for name, (family, settings, strong, share) in train.RUNS.items():
            model = models.build(family, **settings)
            self.assertTrue(3.0e6 < sum(p.numel() for p in model.parameters()) < 4.0e6, name)


if __name__ == "__main__":
    unittest.main()
