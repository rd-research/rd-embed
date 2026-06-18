import torch


def get_device() -> str:
    """Get the best available device for PyTorch operations.

    Priority: CUDA > MPS (Apple Silicon) > CPU

    Returns:
        Device string ('cuda', 'mps', or 'cpu')
    """
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'
