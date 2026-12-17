# Pairwise swap pilot

`pairwise_swap_pilot.py` tests the proposal in `Context_Active_Learning.txt` before
putting a pair scorer into the active learning loop. It loads the repository's
trained MLP (MNIST) or ResNet18 (CIFAR-10) checkpoint, keeps that backbone
frozen, and fits a deterministic ridge head for each counterfactual batch.

For each checkpoint, it samples an unlabeled candidate pool, takes the 20
highest entropy images as a base batch, fixes the first 18, and tests all 45
pairs from the next 10 highest entropy images. It measures validation loss
after fitting the head on labeled images plus each candidate batch. It records
the pair gain `G`, interaction `I`, an oracle additive single-swap baseline,
and whether a positive pair gain occurs while both single swaps are harmful.

With at least three checkpoints, a ridge regressor learns pair gain on all but
one checkpoint and is tested on the held-out checkpoint. The script repeats
this for each checkpoint. A restricted additive regressor receives the same
pair examples and search space. Candidate images and validation images are
disjoint across these splits. They are also absent from the labeled sets of
all checkpoints. The output JSON includes both realized gains and predicted
gains, so a positive prediction does not get counted as an improvement unless
the measured gain is positive.

Example:

Download MNIST/CIFAR-10 once with the repository's usual `run.py` data loader
or `torchvision.datasets` before running the pilot; the pilot reads datasets
from `data/` and does not download them.

```powershell
python scripts/pairwise_swap_pilot.py --dataset MNIST `
  --checkpoints results/mnist_decal_full_batch_loo/MNIST_mlp_decal_seed0/checkpoint.pt `
                results/mnist_decal_full_batch_loo/MNIST_mlp_decal_seed1/checkpoint.pt `
                results/mnist_decal_full_batch_loo/MNIST_mlp_decal_seed2/checkpoint.pt `
  --pool 2000 --validation 300 --max-labeled 500 `
  --test-eval `
  --output results/pairwise_swap_mnist_pool2000.json
```

The labels of candidate and validation images are used offline to calculate
counterfactual targets. With `--test-eval`, the script also fits one head after
the selected batch for each method and reports test accuracy on the untouched
test split. This is a diagnostic, not a full active learning experiment. Its
gains and one-round accuracy apply only to the
frozen embedding and ridge head proxy. It does not retrain the whole backbone.
The sampled entropy pool is also smaller than the full dataset; report the
`pool_sample_size` alongside any result. Comparing active learning methods
eventually requires a separate, label-budget-matched experiment with a truly
held-out test set.
