import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model

class DeepFeatureExtractor:
    """
    Uses a pre-trained CNN (MobileNetV2) to extract high-level features.
    Replaces manual HOG/LBP/Color extraction.
    """
    
    def __init__(self, input_shape=(224, 224, 3)):
        """
        Initializes the MobileNetV2 model excluding the top (classification) layer.
        We use 'GlobalAveragePooling' to get a clean 1D vector.
        """
        self.input_shape = input_shape
        
        # Load MobileNetV2 pre-trained on ImageNet data
        # include_top=False removes the final 1000-class softmax layer
        # pooling='avg' ensures the output is a 1D vector (size 1280)
        base_model = MobileNetV2(weights='imagenet', 
                                 include_top=False, 
                                 input_shape=input_shape, 
                                 pooling='avg')
        
        # We wrap it in a Model for clarity (though base_model is already a model)
        self.model = Model(inputs=base_model.input, outputs=base_model.output)
        
        # Warm-up prediction to ensure everything is loaded in memory
        dummy_input = np.zeros((1, *input_shape))
        self.model.predict(dummy_input, verbose=0)
        print("Deep Learning Feature Extractor (MobileNetV2) Loaded.")

    def preprocess_image(self, img):
        """
        Prepares the OpenCV BGR image for MobileNetV2.
        """
        # 1. Resize to 224x224 (Standard for MobileNet)
        img_resized = cv2.resize(img, (self.input_shape[0], self.input_shape[1]))
        
        # 2. Convert BGR (OpenCV) to RGB (Keras/TensorFlow standard)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # 3. Convert to array and expand dims to (1, 224, 224, 3)
        img_array = img_to_array(img_rgb)
        img_expanded = np.expand_dims(img_array, axis=0)
        
        # 4. Apply MobileNetV2 specific preprocessing (scaling values between -1 and 1)
        return preprocess_input(img_expanded)

    def extract_features(self, img):
        """
        Extracts the 1280-dimensional feature vector.
        
        Args:
            img: Input image (BGR format from OpenCV)
            
        Returns:
            np.array: A 1D numpy array of size 1280.
        """
        if img is None: return None
        
        processed_img = self.preprocess_image(img)
        
        # Predict returns (1, 1280), we flatten it to (1280,)
        features = self.model.predict(processed_img, verbose=0)
        
        return features.flatten()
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
            features = self.extract_features(img)
            if features is not None:
                features_list.append(features)
        
        return np.array(features_list) if features_list else None

# --- Integration Example ---

if __name__ == "__main__":
    # 1. Initialize
    deep_extractor = DeepFeatureExtractor()
    
    #2. Load an image (simulate your loop)
    img = cv2.imread("data/augmented_data/glass/0b71d6e2-68c5-4b96-9690-741358623db9.jpg")
    
    # 3. Extract Features
    # The first run might be slightly slow due to initialization, subsequent ones are fast.
    feature_vector = deep_extractor.extract_features(img)
    
    print(f"Feature Vector Shape: {feature_vector.shape}") 
    print(feature_vector)
    # Output should be (1280,)
    
    # 4. Feed to your EXISTING SVM/KNN pipeline
    # features_scaled = scaler.transform(feature_vector.reshape(1, -1))
    # predictor.predict_svm_with_rejection(features_scaled)