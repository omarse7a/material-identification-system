import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def extract_texture_features(img):
    """
    Extracts Multi-Scale LBP (Local Binary Pattern) features.
    
    We use 'nri_uniform' (Non-Rotation-Invariant Uniform) LBP which has 59 bins for P=8.
    We compute this at two scales (Radius=1 and Radius=3).
    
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
    
    # --- Scale 1: Radius = 1 ---
    lbp_r1 = local_binary_pattern(gray, P, 1, method='nri_uniform').astype(int)
    
    hist_r1 = np.bincount(lbp_r1.ravel(), minlength=59)
    hist_r1 = hist_r1[:59].astype("float")
    hist_r1 /= (hist_r1.sum() + 1e-7)
    
    # --- Scale 2: Radius = 3 ---
    lbp_r3 = local_binary_pattern(gray, P, 3, method='nri_uniform').astype(int)
    
    hist_r3 = np.bincount(lbp_r3.ravel(), minlength=59)
    hist_r3 = hist_r3[:59].astype("float")
    hist_r3 /= (hist_r3.sum() + 1e-7)

    # 4. Concatenate features
    features = np.concatenate([hist_r1, hist_r3])
    
    return features.astype(np.float32)

if __name__ == "__main__":
    # Test generation
    try:
        dummy_img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        feats = extract_texture_features(dummy_img)
        print(f"Success! Features extracted. Shape: {feats.shape}")
        print(f"First 5 values: {feats[:5]}")
    except Exception as e:
        print(f"Error: {e}")