import torch
import numpy as np
import matplotlib.pyplot as plt

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())

# simple visualization test
img = np.random.rand(100, 100)

plt.imshow(img, cmap="hot")
plt.colorbar()
plt.title("Environment OK")
plt.show()