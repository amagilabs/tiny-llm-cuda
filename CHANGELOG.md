# Changelog

## 0.1.1 - 2026-12-01

Fixed
- CUDA kernels returned wrong results or NaN on MLX 0.32.5 and later (found by the weekly latest-dependency check).
  MLX 0.32.5 caches the source it generates for a `cuda_kernel` object by name and template arguments only, so a
  second dtype on the same object ran the first dtype's code (ml-explore/mlx#4568). `common.kernel()` now keeps one
  kernel object per dtype combination on those versions. MLX 0.32.4 takes the old path and decode speed there is
  unchanged. On 0.32.5 the extra lookup costs about 5% decode speed (97 against 102 tokens per second) in our benchmark.
- `tests_refsol/test_week_1_day_6.py` failed with current mlx-lm because its test tokenizer had no
  `apply_chat_template`. The fix is the one upstream made in skyzh/tiny-llm#355.

Added
- `scripts/cuda/test_kernel_dtypes.py`, a regression test that runs one kernel over several dtypes in both orders.
  It is part of the default `scripts/cuda/run_tests.sh` set.

Not changed
- `requirements-cuda.txt` still pins `mlx[cuda13]==0.32.4` and `mlx-lm==0.31.3`. The six tests that need the
  learner's compiled extension fail as before. They are not part of the default set.

- Amagi Labs
