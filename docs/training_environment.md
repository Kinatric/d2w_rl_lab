# Tested training environment

A clean checkout ran 512 environments for 10 updates on an RTX 4090 using the
`newton_mjwarp` physics backend. The run collected 122,880 transitions and
saved the policy and both optimizer states in `model_9.pt`. The table records
the environment used for that run.

| Component | Tested version |
| --- | --- |
| Operating system | Ubuntu 24.04.4 LTS (x86_64) |
| GPU | NVIDIA GeForce RTX 4090 |
| NVIDIA driver | 580.178.04 |
| Python | 3.12.3 |
| Isaac Lab | 3.0.0 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| Newton | 1.6.1 |
| Warp (`warp-lang`) | 1.17.0 |
| MuJoCo / MuJoCo Warp (`mujoco-warp`) | 3.12.0 / 3.12.0 |
| RSL-RL | 3.3.0 from this repository's `source/rsl_rl/` directory |
| TensorBoard | 2.21.0 |

On a new machine, configure Isaac Lab and the physics backend, activate that
Python environment, and follow the [setup instructions](../README.md#setup) to
install the project and verify the assets. The [training commands](../README.md#training)
cover the 512-environment smoke run and the 10,240-environment run from scratch.
