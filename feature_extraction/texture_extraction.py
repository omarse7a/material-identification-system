import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def extract_texture_features(img):
    """
    Extracts Multi-Scale LBP (Local Binary Pattern) features.
    
    We use 'nri_uniform' (Non-Rotation-Invariant Uniform) LBP which has 59 bins for P=8.
    We compute this at two scales (Radius=1 and Radius=3) to capture both 
    fine surface texture and coarser patterns.
    
    Total features: 59 (R=1) + 59 (R=3) = 118 features.
    """
    # 1. Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 2. Resize for consistency
    gray = cv2.resize(gray, (256, 256))

    # 3. Compute LBP at multiple scales
    P = 8
    
    # Scale 1: Radius = 1 (Fine texture)
    lbp_r1 = local_binary_pattern(gray, P, 1, method='nri_uniform')
    hist_r1, _ = np.histogram(lbp_r1.ravel(), bins=59, range=(0, 59))
    
    # Scale 2: Radius = 3 (Coarse texture)
    lbp_r3 = local_binary_pattern(gray, P, 3, method='nri_uniform')
    hist_r3, _ = np.histogram(lbp_r3.ravel(), bins=59, range=(0, 59))

    # 4. Concatenate features
    hist_r3 = hist_r3.astype(np.float32)
    hist_r3 = hist_r3 / (hist_r3.sum() + 1e-6)  # Normalize
    hist_r1 = hist_r1.astype(np.float32)
    hist_r1 = hist_r1 / (hist_r1.sum() + 1e-6)  # Normalize
    features = np.concatenate([hist_r1, hist_r3])
    
    return features.astype(np.float32)