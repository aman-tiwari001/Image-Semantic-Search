import torch

# Script to check whether your Nvidia GPU is being identIfied or not
if torch.cuda.is_available():
    print("CUDA-enabled GPU detected!")
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("GPU Memory:")
    print("  Allocated:", round(torch.cuda.mem_get_info()[1] / 1024**3, 1), "GB")
    print("  Available:", round(torch.cuda.mem_get_info()[0] / 1024**3, 1), "GB")
else:
    print("No CUDA-enabled GPU found. Using CPU.")
