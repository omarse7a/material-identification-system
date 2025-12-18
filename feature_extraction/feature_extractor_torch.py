import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights
import cv2
import numpy as np
from PIL import Image

class DeepFeatureExtractor:
    def __init__(self, use_gpu=False):
        """
        Initializes MobileNetV2 in PyTorch, removing the classification head 
        to output raw feature vectors (length 1280).
        """
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        print(f"Loading MobileNetV2 on device: {self.device}")

        # 1. Load Pre-trained Model
        # using IMAGENET1K_V1 weights (standard ImageNet training)
        weights = MobileNet_V2_Weights.IMAGENET1K_V1
        self.model = models.mobilenet_v2(weights=weights)

        # 2. "Decapitate" the Model (Remove Classification Layer)
        # MobileNetV2 structure: features -> avgpool -> classifier
        # We replace the final 'classifier' layer with an Identity mapping.
        # This passes the 1280-length vector directly through.
        self.model.classifier = nn.Identity()

        # 3. Set to Evaluation Mode (Critical for Batch Norm/Dropout)
        self.model.to(self.device)
        self.model.eval()

        # 4. Define Preprocessing Pipeline (Standard ImageNet transforms)
        # PyTorch models expect specific normalization: mean=[0.485, ...], std=[0.229, ...]
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),            # Convert Numpy array to PIL Image
            transforms.Resize(256),             # Resize slightly larger
            transforms.CenterCrop(224),         # Crop center square
            transforms.ToTensor(),              # Convert to Tensor (0-1 range)
            transforms.Normalize(               # Standard ImageNet Normalization
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract_features(self, img_bgr):
        """
        Args:
            img_bgr: Input image in OpenCV BGR format.
        Returns:
            np.array: 1D Feature Vector (length 1280)
        """
        if img_bgr is None: return None

        # 1. Convert BGR (OpenCV) to RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # 2. Preprocess
        # Result is (3, 224, 224)
        input_tensor = self.preprocess(img_rgb)
        
        # 3. Add Batch Dimension
        # Result is (1, 3, 224, 224)
        input_batch = input_tensor.unsqueeze(0).to(self.device)

        # 4. Inference
        with torch.no_grad(): # Disable gradient calculation for speed
            features = self.model(input_batch)
        
        # 5. Convert back to Numpy 1D Array
        # .cpu() moves data back to RAM, .numpy() converts to array, .flatten() makes it 1D
        return features.cpu().numpy().flatten()

# --- Usage with your existing SVM/KNN code ---
if __name__ == "__main__":
    # Initialize once
    extractor = DeepFeatureExtractor()

    # Simulate an image
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Extract
    features = extractor.extract_features(dummy_img)
    
    print(f"Feature Vector Shape: {features.shape}")
    # Output: (1280,)
    
    # Example: Feed to scaler -> SVM
    # features_scaled = scaler.transform(features.reshape(1, -1))
    # pred = svm.predict(features_scaled)