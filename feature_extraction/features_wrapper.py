import cv2
import numpy as np
import os
import pandas as pd
from color_distribution import extract_color_distribution
from edge_detection import extract_edge_features
from texture_extraction import extract_texture_features


def get_dataset_combined_features(image_paths):
    """
    Given a list of image paths, extracts and combines features from each image.
    Args:
        image_paths (list): List of paths to image files.   
    Returns:
        DataFrame: a data frame with a 'combined_features' column for each image.
    """
    data_list = []
    
    for path in image_paths:
        features = _get_combined_features(path)
        
        if features is not None:
            data_list.append({'combined_features': features})

    df = pd.DataFrame(data_list)
    return df


FEATURE_PIPELINE = [
    extract_color_distribution,
    extract_edge_features,
    extract_texture_features
]

def _get_combined_features(image_path):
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

    extracted_features = []
    for extractor in FEATURE_PIPELINE:
        feature_vec = extractor(img)
        extracted_features.append(feature_vec)

    if extracted_features:
        full_feature_vector = np.hstack(extracted_features)
        return full_feature_vector
    else:
        return None    
        

    # color_vec = extract_color_distribution(img)
    # edge_vec = extract_edge_features(img)   

    # full_feature_vector = np.hstack([color_vec, edge_vec])
    # return full_feature_vector

if __name__ == "__main__":
    test_path = "data/dataset/cardboard/0a852349-3675-4471-9f16-bed7d5f7ec76.jpg" 
    
    if os.path.exists(test_path):
        vector = _get_combined_features(test_path)
        if vector is not None:
            print(f"Successfully extracted features.")
    else:
        print("Test image not found. Please check the path.")