"""
Backward-compatible shim for EmbeddingSCSPruner (formerly PyTorchSCSPruner).
"""

from scs_pruner.core import EmbeddingSCSPruner, PyTorchSCSPruner

__all__ = ["EmbeddingSCSPruner", "PyTorchSCSPruner"]

if __name__ == "__main__":
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pruner = EmbeddingSCSPruner(tau_collision=0.65, device=device)
    emb = torch.randn(5, 768, device=device)
    emb[3] = emb[1] + torch.randn(768, device=device) * 0.05
    tokens = torch.randint(1, 1000, (5, 64), device=device)
    # Give doc 1 and doc 3 high token overlap
    tokens[3, :60] = tokens[1, :60]
    times = torch.tensor([10.0, 2024.0, 50.0, 2025.0, 15.0], device=device)

    keep, col_mat = pruner(emb, tokens, times)
    print("EmbeddingSCSPruner Test Successful!")
    print("Kept Mask:", keep)
    assert not keep[1].item() and keep[3].item()
