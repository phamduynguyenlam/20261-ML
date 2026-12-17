# Pairwise swap pilot, 17 December 2026

This pilot uses the existing MNIST MLP and CIFAR-10 ResNet18 checkpoints from
the repository. For each dataset and pool size, three checkpoint seeds are
evaluated separately. A 20-image entropy batch retains 18 images; the next 10
highest entropy candidates form 45 pairs. For each pair, a frozen embedding
and ridge head proxy is fitted with 500 labeled images and evaluated on 120
validation images (small pool) or 300 (large pool). Candidate and validation
images are disjoint between the three states and were unlabeled in every
checkpoint. The pair predictor trains on two states and is tested on the third,
rotating the held-out state. The additive predictor gets the same 45 pair
examples but only sum-of-single features.

The table reports average realized reduction in validation cross-entropy after
the predicted swap. A negative value means it increased loss. The oracle uses
the measured pair gains to pick the best pair, so it is diagnostic only.

| Dataset | Sampled pool | Pairs with G > 0 | Strict pair synergy | Pair predictor mean G | Additive predictor mean G | Oracle mean G |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 256 | 42/135 | 0/135 | -0.000938 | -0.000851 | 0.000311 |
| MNIST | 2,000 | 101/135 | 0/135 | 0.001030 | 0.001503 | 0.001743 |
| CIFAR-10 | 512 | 29/135 | 0/135 | -0.000159 | -0.000068 | 0.000595 |
| CIFAR-10 | 2,000 | 71/135 | 0/135 | 0.000059 | 0.000033 | 0.000874 |

For the 2,000-image pool runs, one simulated query batch per method was then
added to the 500 labeled images used by the ridge head, and the head was fitted
again. Mean accuracy on the untouched 10,000-image test set across three
held-out checkpoint seeds was:

| Dataset | Entropy | Pair predictor | Additive predictor |
|---|---:|---:|---:|
| MNIST | 89.6967% | 89.7400% | 89.7533% |
| CIFAR-10 | 72.7767% | 72.7500% | 72.7367% |

Strict pair synergy means `G > 0` while both single swaps have gain at most
zero. Some pairs had positive interaction `I`, but none met the stronger
condition. In the larger MNIST pilot, the learned pair predictor gained less
than the additive predictor; in the larger CIFAR-10 pilot it gained slightly
more, by about 0.000026 loss. The pilot therefore does not show a reliable
advantage for pair interaction. The oracle's positive gains show some room for
better selection, but its candidate labels are unavailable during actual
active learning.

These are one-round frozen-head results, not a multi-round active learning
curve after retraining the full network. The CIFAR-10
checkpoints were trained with 5,000 labels, while the ridge proxy uses a
500-label subset for speed. The entropy batch is selected from a random pool
sample, not the full unlabeled dataset. Pool-size rows also use different
validation sets and sizes, so they are separate pilots rather than a causal
pool-size comparison. A decision about actual active learning accuracy needs
an online comparison with a separate test set and the same label budget for
each method.

Raw reports: [MNIST 256](pairwise_swap_mnist_pilot.json),
[MNIST 2,000](pairwise_swap_mnist_pool2000.json),
[CIFAR-10 512](pairwise_swap_cifar10_pilot.json), and
[CIFAR-10 2,000](pairwise_swap_cifar10_pool2000.json).
