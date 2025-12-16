import cv2
import os
import matplotlib.pyplot as plt


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def extract_color_distribution(image_path, root_dir=None, bins=(8, 8, 8)):
    """
        Extracts a 1D color distribution vector from an image.
        Args:
            image_path: Relative path to image from project root
            root_dir: Optional root directory override (defaults to PROJECT_ROOT)
            bins: Histogram bins for each color channel
        Returns:
        np.array: A 1D array of normalized values.
            Vector size = bins[0] * bins[1] * bins[2]
    """
    if root_dir is None:
        root_dir = PROJECT_ROOT
    full_path = os.path.join(root_dir, image_path)

    image = cv2.imread(full_path)
    if image is None:
        return None

    # B, G, R ranges
    ranges = [0, 256, 0, 256, 0, 256]

    hist = cv2.calcHist([image], [0, 1, 2], None, bins, ranges)

    cv2.normalize(hist, hist)
    return hist.flatten()


# For Debugging/viewing
def visualize_color_distribution(image_path, root_dir=None):
    """
     Re-calculates the steps to show:
        1. The Image
        2. Color dist before flattening
    """
    if root_dir is None:
        root_dir = PROJECT_ROOT

    full_path = os.path.join(root_dir, image_path)
    img = cv2.imread(full_path)
    if img is None:
        print(f"Error: Could not find image at {full_path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    colors = ('b', 'g', 'r')
    labels = ('Blue', 'Green', 'Red')


    fig = plt.figure(figsize=(10, 5))

    # The Image
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img_rgb)
    ax1.set_title("Original Image")
    ax1.axis('off')

    # The RGB Distribution
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_title("Color Distribution (R, G, B)")

    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        ax2.plot(hist, color=color, label=labels[i])
        ax2.set_xlim([0, 256])

    ax2.set_xlabel("Pixel Value (0=Dark, 255=Bright)")
    ax2.set_ylabel("Pixel Count")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.show()
if __name__ == "__main__":
    visualize_color_distribution('dataset/cardboard/3a3a19b1-13c6-4ef9-a821-09fc0c9575d2.jpg')
