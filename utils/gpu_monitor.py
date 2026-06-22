import torch

def get_gpu_memory():
    return torch.cuda.memory_allocated() / (1024**2)