import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops


class FeatureExtractor:
    """
    A unified class for extracting all types of features from images.
    Combines color distribution, edge features, texture features, and extra features.
    """
    
    def __init__(self, color_bins=(8, 8, 8)):
        """
        Initialize the FeatureExtractor.
        
        Args:
            color_bins: Histogram bins for each color channel (H, S, V).
        """
        self.color_bins = color_bins
    
    def extract_color_distribution(self, img):
        """
        Extracts a 1D color distribution vector from an image.
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: A 1D array of normalized values.
                Vector size = bins[0] * bins[1] * bins[2]
        """
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        ranges = [0, 180, 0, 256, 0, 256]
        hist = cv2.calcHist([img_hsv], [0, 1, 2], None, self.color_bins, ranges)
        cv2.normalize(hist, hist)
        return hist.flatten()
    
    def extract_edge_features(self, img):
        """
        Extracts a 1D feature vector representing the edges inside the image using HOG.
        
        Args:
            img: The input image (BGR format)
            
        Returns:
            np.array: A 1D numpy array containing the edge features.
        """
        resized_img = cv2.resize(img, (64, 128))
        grey_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

        features = hog(
            grey_img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=False,
            feature_vector=True
        )
        
        return features
    
    def extract_texture_features(self, img):
        """
        Extracts Multi-Scale LBP (Local Binary Pattern) features.
        
        We use 'nri_uniform' (Non-Rotation-Invariant Uniform) LBP which has 59 bins for P=8.
        We compute this at two scales (Radius=1 and Radius=3) to capture both 
        fine surface texture and coarser patterns.
        
        Total features: 59 (R=1) + 59 (R=3) = 118 features.
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: 118-dimensional texture feature vector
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
        hist_r1, _ = np.histogram(lbp_r1.ravel(), bins=59, range=(0, 59), density=True)
        
        # Scale 2: Radius = 3 (Coarse texture)
        lbp_r3 = local_binary_pattern(gray, P, 3, method='nri_uniform')
        hist_r3, _ = np.histogram(lbp_r3.ravel(), bins=59, range=(0, 59), density=True)

        # 4. Concatenate features
        features = np.concatenate([hist_r1, hist_r3])
        
        return features.astype(np.float32)
    
    def extract_hsv_color_stats(self, img):
        """
        Extracts HSV color statistics.
        
        Good for transparency (Low Saturation) vs Branding (High Saturation).
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: 6-dimensional feature vector (Mean and Std of H, S, V channels)
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        (means, stds) = cv2.meanStdDev(hsv)
        
        features = []
        features.extend(means.flatten())
        features.extend(stds.flatten())
        
        return np.array(features, dtype=np.float32)
    
    def extract_hu_moments(self, img):
        """
        Extracts Hu Moments (shape invariants).
        
        Good for Shape: Crushed Cans vs Smooth Bottles.
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: 7-dimensional feature vector (Hu moments with log transform)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        moments = cv2.moments(gray)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        features = []
        # Log transform to handle scale (Hu moments are tiny)
        for i in range(7):
            val = hu_moments[i]
            if val != 0:
                # Sign-preserved log
                features.append(-1 * np.sign(val) * np.log10(np.abs(val)))
            else:
                features.append(0)
        
        return np.array(features, dtype=np.float32)
    
    def extract_glcm_properties(self, img):
        """
        Extracts GLCM (Gray-Level Co-occurrence Matrix) texture properties.
        
        Good for Surface: Shininess/Gloss detection.
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: 5-dimensional feature vector (Contrast, Dissimilarity, 
                     Homogeneity, Energy, Correlation)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize to speed up GLCM calculation
        gray_small = cv2.resize(gray, (64, 64))
        
        # Calculate GLCM (1 pixel distance, average over 4 angles)
        glcm = graycomatrix(gray_small, distances=[1], 
                           angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                           levels=256, symmetric=True, normed=True)
        
        # Extract properties (mean across angles)
        features = [
            graycoprops(glcm, 'contrast').mean(),
            graycoprops(glcm, 'dissimilarity').mean(),
            graycoprops(glcm, 'homogeneity').mean(),
            graycoprops(glcm, 'energy').mean(),
            graycoprops(glcm, 'correlation').mean()
        ]
        
        return np.array(features, dtype=np.float32)
    
    def extract_extra_features(self, img):
        """
        Extracts 18 additional features by combining:
        - 6 HSV Color Stats (Mean/Std of H, S, V)
        - 7 Hu Moments (Shape Invariants)
        - 5 GLCM Texture Properties (Contrast, Energy, etc.)
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: 18-dimensional feature vector
        """
        hsv_stats = self.extract_hsv_color_stats(img)
        hu_moments = self.extract_hu_moments(img)
        glcm_props = self.extract_glcm_properties(img)
        
        return np.hstack([hsv_stats, hu_moments, glcm_props])
    
    def extract_all_features(self, img):
        """
        Extracts and combines all features from an image.
        
        Args:
            img: Input image (BGR format)
            
        Returns:
            np.array: Combined feature vector containing all extracted features
                     Total: 512 + 3780 + 118 + 6 + 7 + 5 + 4 = 4432 features
        """
        color_vec = self.extract_color_distribution(img)           # 512 features
        edge_vec = self.extract_edge_features(img)                 # 3780 features
        texture_vec = self.extract_texture_features(img)           # 118 features
        hsv_stats = self.extract_hsv_color_stats(img)              # 6 features
        hu_moments = self.extract_hu_moments(img)                  # 7 features
        glcm_props = self.extract_glcm_properties(img)             # 5 features
        
        return np.hstack([color_vec, edge_vec, texture_vec, hsv_stats, 
                         hu_moments, glcm_props])
    
    def extract_features_from_paths(self, image_paths):
        """
        Extracts features from multiple images.
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            np.array: 2D array where each row is a feature vector for one image
        """
        features_list = []
        
        for path in image_paths:
            img = cv2.imread(path)
            features = self.extract_all_features(img)
            if features is not None:
                features_list.append(features)
        
        return np.array(features_list) if features_list else None