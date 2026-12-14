# Vendored: FACE explainer (mlpxai)

Copied unchanged from https://github.com/CarlesBou/mlpxai (commit 62304e4), `src/mlpxai/explainers/face/`.
License: CC0 1.0 (see LICENSE-CC0.md).

Carles-Bou, J. L., & Carmona, E. J. (2026). Achieving faithful explainability in feedforward neural networks
through accurately computed feature attribution. Neural Networks 195, 108277. doi:10.1016/j.neunet.2025.108277

The code imports Keras 2 internals (`keras.engine`, `keras.utils.generic_utils.get_custom_objects`), so it needs
TensorFlow 2.10 on Python 3.10. `src/mlp_face.py` documents the `uv run` command for that environment.
