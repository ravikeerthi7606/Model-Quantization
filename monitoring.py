import torch
import time

torch.cuda.reset_peak_memory_stats()

start = time.time()

# Your training loop here

torch.cuda.synchronize()

elapsed = time.time() - start

peak_memory = (
    torch.cuda.max_memory_allocated() / 1024**2
)

print("Time:", elapsed)
print("Peak memory:", peak_memory, "MB")