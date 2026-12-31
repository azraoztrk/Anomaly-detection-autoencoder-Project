import numpy as np
import pandas as pd
import torch
import sklearn
import matplotlib.pyplot as plt

print("Numpy:", np.__version__)
print("pandas:", pd.__version__)
print("pytorch:", torch.__version__)
print("scikit-learn:", sklearn.__version__)

print("MPS available:", torch.backends.mps.is_available())
print("MPS built:", torch.backends.mps.is_built())