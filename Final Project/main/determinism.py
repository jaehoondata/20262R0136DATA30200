"""Same output for the same input on the same machine, for the GPU stage `depth`.

With these settings and `depth.refine_steps: 0`, two runs of MoGe-3 on the same machine give the same
depth byte for byte. MoGe-3's sparse 3D refinement (refine_steps > 0) stays nondeterministic even with
them (its sparse convolutions run in a separate CUDA library), so the pipeline uses refine_steps 0.
A different GPU or library version can still give a different result.

SAM 3D Objects (stage `object_mesh`) does not use them: with them two runs still gave different meshes,
and the stage ran out of memory on a 24 GB GPU.
"""
import os


def make_deterministic():
    """Call at the start of a stage, before the model is built (cuBLAS reads its setting at first use)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
