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

    # B, G, R ranges
    ranges = [0, 256, 0, 256, 0, 256]

    hist = cv2.calcHist([img], [0, 1, 2], None, bins, ranges)

    cv2.normalize(hist, hist)
    return hist.flatten()


# For Debugging/viewing
def visualize_color_distribution(img):
    """
     Re-calculates the steps to show:
        1. The Image
        2. Color dist before flattening
    """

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
    image = cv2.imread('data/dataset/cardboard/3a3a19b1-13c6-4ef9-a821-09fc0c9575d2.jpg')
    visualize_color_distribution(image)
