# SparseCore Shakespeare Example Testdata

Cross-topology checkpoint test fixtures for the SparseCore Shakespeare NNX
example are generated at build time on CPU.

## Build-Time Generation

*   `:checkpoint_2x2x2` (`genrule` in `../BUILD`): runs
    `../generate_checkpoint.py` on an 8-device simulated CPU mesh
    (`jax_num_cpu_devices=8`) with TPU v5 SparseCore metadata resolved via
    `jax.sharding.AbstractMesh`, producing `testdata/checkpoint-2x2x2.tgz`.
*   `:converted_checkpoint_2x2x1` (`genrule` in `../BUILD`): converts
    `:checkpoint_2x2x2` to a 4-device (2x2x1) topology using
    `offline_converter`, producing `testdata/converted-2x2x1.tgz`.
