import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model
import os

class DeepFeatureExtractor:
    
    def __init__(self, input_shape=(224, 224, 3)):
        self.input_shape = input_shape
        
        # Weights='imagenet' gives it general knowledge
        base_model = EfficientNetV2B0(weights='imagenet', 
                                    include_top=False,
                                    input_shape=input_shape, 
                                    pooling='avg')
        
        self.model = Model(inputs=base_model.input, outputs=base_model.output)
        
        # Warmup prediction to load GPU/CPU libraries
        dummy = np.zeros((1, *input_shape))
        self.model.predict(dummy, verbose=0)
        print("Deep Learning Feature Extractor (EfficientNetB0) Loaded.")

    def preprocess_image(self, img):
        if img is None: return None

        img_resized = cv2.resize(img, (self.input_shape[0], self.input_shape[1]))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_array = img_to_array(img_rgb)
        
        # EfficientNetB0 expects inputs [0-255], it handles scaling internally.
        return preprocess_input(img_array)

    def extract_single(self, img, use_tta=True):

        if img is None: return None
        
        # Preprocess original
        processed_img = self.preprocess_image(img)
        
        if use_tta:
            # Create a Horizontal Flip
            img_flipped = cv2.flip(img, 1)
            processed_flipped = self.preprocess_image(img_flipped)
            
            # Stack them: Shape becomes (2, 224, 224, 3)
            batch = np.stack([processed_img, processed_flipped])
            
            # Predict both at once
            features_batch = self.model.predict(batch, verbose=0) # Shape (2, 1280)
            
            return np.mean(features_batch, axis=0)
        else:
            # Standard single extraction
            batch = np.expand_dims(processed_img, axis=0)
            return self.model.predict(batch, verbose=0).flatten()

    def extract_features_from_paths(self, image_paths, batch_size=32):
        features_list = []
        
        # Loop through paths in chunks of `batch_size`
        total = len(image_paths)
        print(f"Starting batch extraction for {total} images...")
        
        for i in range(0, total, batch_size):
            # Get chunk of paths
            batch_paths = image_paths[i : i + batch_size]
            batch_images = []
            
            # Load images in this chunk
            for path in batch_paths:
                img = cv2.imread(path)
                if img is not None:
                    # Preprocess and add to list
                    batch_images.append(self.preprocess_image(img))
            
            if len(batch_images) > 0:
                # Convert list to numpy batch: (N, 224, 224, 3)
                batch_stack = np.array(batch_images)
                
                # Predict entire batch at once
                batch_preds = self.model.predict(batch_stack, verbose=0)
                features_list.extend(batch_preds)
                
            print(f"Processed {min(i+batch_size, total)}/{total}")

        return np.array(features_list)