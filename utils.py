import numpy as np
from typing import Tuple
import torch


# def reshape_to_original(detection_map: np.ndarray, original_shape: Tuple[int, int]) -> np.ndarray:
#     """
#     Reshape the detection results into the shape of the original image
#
#     Parameters:
#     detection_map: Flattened detection results [H*W]
#     original_shape: Original image shape (H, W)
#
#     return:
#     Reshaped detection map [H, W]
#     """
#     return detection_map.reshape(original_shape)

# Data preprocessing
def preprocess_hsi_data(hsi_cube: np.ndarray,
                        normalize: bool = True) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Preprocess hyperspectral data

    Parameters:
    hsi_cube: Hyperspectral data cube [H, W, b]
    normalize: Whether to normalize

    return:
    X: Flattened data [H*W, b]
    original_shape: Original shape (H, W)
    """
    H, W, b = hsi_cube.shape
    X = hsi_cube.reshape(-1, b).astype(np.float32)

    if normalize:
        # Normalize to [0, 1]
        X_min = X.min(axis=0, keepdims=True)
        X_max = X.max(axis=0, keepdims=True)
        X = (X - X_min) / (X_max - X_min + 1e-8)

    return torch.tensor(X, dtype=torch.float32), H, W, b