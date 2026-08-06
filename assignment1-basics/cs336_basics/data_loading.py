from typing import Union
import numpy as np
import torch

def get_batch(dataset: np.ndarray, batch_size: int, context_length: int, device: Union[str, torch.device]):
    # Valid start indices are: 0, 1, ..., len(dataset) - context_length - 1
    starts = np.random.randint(low=0, high=len(dataset) - context_length, size=batch_size)
    inputs = np.stack([dataset[start : start + context_length] for start in starts])
    targets = np.stack([dataset[start + 1 : start + context_length + 1] for start in starts])

    # Cross-entropy expects token IDs to have dtype torch.long.
    inputs_tensor = torch.tensor(inputs, dtype=torch.long, device=device)
    targets_tensor = torch.tensor(targets, dtype=torch.long, device=device)
    return inputs_tensor, targets_tensor