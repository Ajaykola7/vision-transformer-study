# vision-transformer-study

A Vision Transformer and a ResNet of the same size, written from scratch in PyTorch and trained from random weights
on the same 100,000 small images, to measure the things usually said about them: that a transformer needs more data
or heavier augmentation, what its position information and its patch size are worth, how each model copes when a
picture is scrambled or partly hidden, and how far across the picture the transformer's attention reaches.

At this size the ResNet wins clearly, 52.6% against 43.8% on Tiny ImageNet's 200 classes, and the transformer loses
more when the images are cut to a quarter. Heavy augmentation hurt both models when they had all the images, and
helped the transformer when it had a quarter of them. The transformer copes far better with shuffled and hidden
patches, its attention spreads over most of the picture even in the first layers, and its learned positions mostly
say how far a patch is from the centre.

## Results

![Accuracy of every run, accuracy during training, accuracy with shuffled and with hidden patches, how far each
attention head looks, and how alike the learned positions are](docs/overview.png)

| Run | Training images | Validation accuracy | Top five | On training images | Training |
|---|---|---|---|---|---|
| ResNet, basic augmentation | 100,000 | **52.6%** | 77.7% | 72.3% | 22 min |
| ResNet, strong augmentation | 100,000 | 51.3% | 76.5% | 64.4% | 22 min |
| ViT, basic augmentation | 100,000 | **43.8%** | 70.1% | 66.4% | 25 min |
| ViT, strong augmentation | 100,000 | 39.2% | 66.5% | 51.6% | 27 min |
| ViT without positions (strong) | 100,000 | 33.3% | 61.1% | 44.4% | 27 min |
| ViT, convolution stem (strong) | 100,000 | 43.8% | 70.1% | 58.3% | 29 min |
| ViT, 16 x 16 pixel patches (strong) | 100,000 | 24.8% | 49.4% | 32.6% | 8 min |
| ResNet, basic augmentation | 25,000 | 37.9% | 63.3% | 100.0% | 21 min |
| ViT, basic augmentation | 25,000 | 27.5% | 50.3% | 99.9% | 25 min |
| ViT, strong augmentation | 25,000 | 33.6% | 58.7% | 78.5% | 27 min |

Guessing would score 0.5%.

- **At this size the ResNet wins by 9 points**, 52.6% against 43.8% with each model's better recipe, with 6% fewer
  parameters (3.43 million against 3.65 million) and 15% less training time. It also reads images faster: 4,204 a
  second on the laptop's GPU against 3,477.
- **Strong augmentation hurt with all the images and helped with a quarter of them.** With 100,000 images, mixup,
  CutMix, label smoothing and stochastic depth cost the ViT 4.6 points and the ResNet 1.3. Neither model had
  overfitted: with the basic recipe they got only 66% and 72% of their own training images right after 15 passes,
  so there was little for regularisation to fix. With 25,000 images both models learn their training images by
  heart (100% and 99.9%), and there the strong recipe lifts the ViT from 27.5% to 33.6%. Whether it would lift the
  ResNet too was not tried.
- **The ViT suffers more from less data.** With the same basic recipe and a quarter of the images, the ResNet keeps
  72% of its accuracy (37.9% against 52.6%) and the ViT 63% (27.5% against 43.8%).
- **Position information and patch size matter most.** Without positions the ViT loses 5.9 points, and, as a test
  says it must, it cannot tell a shuffled picture from the original: 33.3% however the patches are shuffled. Patches
  of 16 x 16 pixels, 16 per image instead of 64, cost 14.4 points but train 3.4 times faster. A few small
  convolutions in place of the single patch layer gain 4.6 points with the same recipe.
- **The ViT copes far better with scrambled and hidden pictures.** With the picture cut into the ViT's 64 patches and
  shuffled, the ViT keeps 29.9% (basic) and 28.6% (strong), while the ResNet falls to 4.7% and 8.7%. With half of the
  patches greyed out the ViT keeps 18.1% and the ResNet 4.3% (both basic). The convolution stem, which looks across
  patch borders, loses most of this advantage: 10.2% when shuffled.
- **Attention reaches across most of the picture from the start.** A head that spread its attention evenly would
  look 33.1 pixels away on average. The heads of the two plain ViTs look between 24.4 and 35.4 pixels away; the most
  local are in the second layer (25.5 and 25.8 on average), and from the fifth layer on they are close to even.
- **The learned positions mostly say how far a patch is from the centre.** How alike two patches' position codes are
  follows the difference in their distances from the centre (correlation -0.61, ViT with strong augmentation) more
  than the distance between the patches (-0.33). The two top corners have almost the same code (0.98), while the
  centre and a corner have opposite ones (-0.71): the rings in the last panel. With 16 x 16 pixel patches the pattern
  is almost purely about the centre: -0.74 against -0.03.

Training all ten runs took 3.9 hours on the laptop's GPU; evaluating them took 3 minutes.

## How it works

1. **Two models of 3.4 and 3.6 million parameters** ([`vit/models.py`](vit/models.py)) for 64 x 64 images.
   - *The Vision Transformer* (Dosovitskiy et al., 2021) cuts the image into 8 x 8 pixel patches, 64 of them, turns
     each into a vector, adds a learned position, and runs eight transformer blocks. Nothing in it says that
     neighbouring patches belong together; it has to learn that.
   - *The ResNet* (He et al., 2016) is built from small convolutions, which look at neighbouring pixels first and
     treat every part of the picture alike.
2. **Two training recipes** ([`train.py`](train.py), [`vit/data.py`](vit/data.py)). "Basic" is a random shift and
   mirror. "Strong" adds mixup or CutMix, label smoothing and, for the transformer, stochastic depth. Everything
   else is the same for every run: 15 passes over the data, batch size, optimiser and schedule.
3. **Variations of the transformer**: no position information at all, 16 x 16 pixel patches, and a few small
   convolutions in place of the single patch layer, all with the strong recipe.
4. **Less data.** Both models are also trained on a quarter of the images for the same number of steps: both with
   the basic recipe, and the transformer with the strong one too.
5. **Probes** ([`evaluate.py`](evaluate.py)) on the trained models: accuracy when the picture is cut into tiles that
   are put back in a random order, accuracy when a share of the patches is greyed out, how many pixels away each
   attention head looks on average, and whether the learned positions of two patches are more alike the closer the
   patches are or the closer their distances from the centre are.

Accuracy is measured once, after the last step, on the 10,000 validation images; nothing is selected on them.

## Limits

- **Small images and a small dataset.** Tiny ImageNet at 64 x 64 is far from the scale at which transformers
  overtake convolutions; this measures the small end of that story.
- **One recipe each, not a search.** Both models share one learning rate and schedule; either might gain from
  tuning of its own.
- **Each run was trained once**, with one seed, for 15 passes.
- Trained weights are not included. Tiny ImageNet comes from ImageNet, whose images are for non-commercial research.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download [Tiny ImageNet](http://cs231n.stanford.edu/tiny-imagenet-200.zip) (about
250 MB) and unpack it in `../datasets/tiny-imagenet`, or pass `--data` with the unpacked `tiny-imagenet-200` folder.

```bash
python3 train.py --run vit-strong            # or any other run listed at the top of train.py
python3 evaluate.py                          # every trained run, and the probes
python3 scripts/plot.py
```

## Tests

15 tests: the random shift and mirror; mixup and CutMix mixing labels in the same proportion as pixels; shuffling
keeping every tile; greying out the asked share of patches; normalising; shapes and saving; a transformer without
positions not noticing the order of its patches; attention maps summing to one; fixed positions all different;
stochastic depth; a small transformer learning where a square is; accuracy and its top-five form; the attention
distance on cases worked out by hand; the position-code correlations on made-up codes that follow only the distance
between patches or only the distance from the centre; and every run being buildable.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). Tiny ImageNet is from Stanford's CS231n course and is not included.
