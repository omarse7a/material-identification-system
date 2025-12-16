import cv2
import numpy as np
from skimage.feature import hog
import matplotlib.pyplot as plt


def extract_edge_features(img):
    """
    Extracts a 1D feature vector representing the edges inside the image
    Args:
        image: The input image.
    Returns:
        np.array: A 1D numpy array containing the shape features.
    """

    resized_img = cv2.resize(img, (64, 128))
    grey_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

    plt.axis("off")
    plt.imshow(grey_img, cmap="gray")
    plt.show()

    features = hog(
        grey_img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True
    )

    print(features.shape)

    return features