"""Device helpers: the engine runs on CUDA (Triton kernels, CUDA graphs) and, for tiny models / tests, on CPU through
torch reference paths of every kernel (no graphs)."""
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CUDA = DEV == "cuda"


def sync():
    if CUDA:
        torch.cuda.synchronize()
