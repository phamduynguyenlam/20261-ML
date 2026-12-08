# Vendored BatchBALD redux

Source: https://github.com/BlackHC/batchbald_redux

Pinned commit: `e56c2607ceafc312a99c32b521bdd2355e4716fe`.

`batchbald.py` and `joint_entropy.py` were copied from `batchbald_redux/`
at that commit. `LICENSE` and `NOTICE` are preserved byte for byte
(Apache-2.0, copyright Andreas Kirsch).

Local modifications:

- Relative imports and a fixed chunk scheduler replace `toma` (no OOM retries).
- Entropy inputs/intermediates use float64. `xlogy` defines `0 log 0 = 0`;
  invalid probabilities, sampling densities and non-finite scores raise errors.
  A log probability of `-inf` is allowed as a zero class probability.
- Batched matrix multiplication replaces candidate-by-candidate matmul inside
  chunks of 128 to reduce Python/GPU dispatch overhead.
- Validate joint sample count (at least K, divisible by K), query sizes and
  normalized log probabilities. Stable BALD sorting resolves ties consistently.
  The first greedy step uses the same marginal entropy computation as BALD,
  including numerical ties; all subsequent steps use joint entropy.
- Greedy joint mutual information and the original dynamic exact-to-sampled
  threshold (`C ** number_of_selected_variables > num_samples`) are retained.
  This is not top-k BALD.

The local `_utils.py` and package initializers are integration support files.
