import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def extract_texture_features(img, radius=1, method='uniform'):
    """
    Extracts a 1D feature vector representing the texture of the image using Local Binary Patterns (LBP).
    Args:
        img: The input image.
        n_points: Number of neighbouring points.
        radius: Radius of circle i.e. distance from the center pixel.
        method: Method to determine the pattern.
    Returns:
        np.array: A 1D numpy array containing the texture features.
    """
    n_points = 8 * radius  # Number of points
    
    # Convert to grayscale for lbp to work on
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Compute LBP
    lbp = local_binary_pattern(gray_img, n_points, radius, method)

    # Compute histogram i.e. distribution of patterns/textures
    n_bins = int(lbp.max() + 1) # Number of different labels
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins),density=True)

    return hist
