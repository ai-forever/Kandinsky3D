"""Pure environment configuration helpers for native extension builds."""

import re


def configure_torch_arch_list(environ, detected_arch: str) -> str:
    """Use the detected GPU architecture if no list is set or the list has versions below 8.0."""
    supplied = environ.get("TORCH_CUDA_ARCH_LIST")
    # Conda's cuda-nvcc sets a default list that starts at 5.0; the kernels require SM80 or later.
    if supplied is None or any(float(arch) < 8 for arch in re.findall(r"\d+\.\d+", supplied)):
        environ["TORCH_CUDA_ARCH_LIST"] = detected_arch
    return environ["TORCH_CUDA_ARCH_LIST"]
