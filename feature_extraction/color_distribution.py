import cv2
import matplotlib.pyplot as plt

def extract_color_distribution(img, bins=(8, 8, 8)):
    """
        Extracts a 1D color distribution vector from an image.
        Args:
            img: Input image file
            bins: Histogram bins for each color channel
        Returns:
        np.array: A 1D array of normalized values.
            Vector size = bins[0] * bins[1] * bins[2]
    """

    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    ranges = [0, 180, 0, 256, 0, 256]
    hist = cv2.calcHist([img_hsv], [0, 1, 2], None, bins, ranges)
    cv2.normalize(hist, hist)
    return hist.flatten()
