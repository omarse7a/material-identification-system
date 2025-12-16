import cv2
import numpy as np
import os
from color_distribution import extract_color_distribution
from edge_detection import extract_edge_features

def get_combined_features(image_path):
    """
    Reads an image and combines all features into a single flat features vector.
    Args:
        image_path (str): Path to the image file.
        
    Returns:
        np.array: A single 1D numpy array containing all features.
                  Returns None if the image cannot be read.
    """

    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return None

    color_vec = extract_color_distribution(img)
    edge_vec = extract_edge_features(img)
    
    full_feature_vector = np.hstack([color_vec, edge_vec])
    
    return full_feature_vector

if __name__ == "__main__":
    test_path = "dataset/cardboard/0a852349-3675-4471-9f16-bed7d5f7ec76.jpg" 
    
    if os.path.exists(test_path):
        vector = get_combined_features(test_path)
        if vector is not None:
            print(f"Successfully extracted features.")
            print(f"Vector Shape: {vector.shape}") 
    else:
        print("Test image not found. Please check the path.")