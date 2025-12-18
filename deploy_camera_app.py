import cv2
import os
import numpy as np
import joblib
import pandas as pd
from feature_extraction.feature_extractor_flow import DeepFeatureExtractor as de

# --- Configuration ---
BOX_SIZE = 270
MODEL_PATH = 'models/deep_svm.pkl'  # Default to SVM, fallback to KNN if needed
DE = de()
def load_model():
    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}...")
        return joblib.load(MODEL_PATH)
    elif os.path.exists('models/knn_model.pkl'):
        print("SVM model not found, loading KNN model...")
        return joblib.load('models/knn_model.pkl')
    else:
        print("Error: No model found in 'models/' directory.")
        return None

def extract_features_from_image(img):
    """
    Extracts features directly from an image array (ROI).
    """
    return DE.extract_features(img)
    

SVM_THRESHOLD = 0.45  # Confidence threshold for SVM

def main():
    # 1. Load Model
    model = load_model()
    if model is None:
        return

    # 2. Start Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera started.")
    print(f"Press 'SPACE' to capture and predict.")
    print("Press 'q' to quit.")

    prediction_text = "Ready"
    probability_text = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # 3. Define ROI (Region of Interest) Box
        height, width, _ = frame.shape
        
        # Calculate center
        center_x, center_y = width // 2, height // 2
        
        # Calculate top-left corner of the box
        x1 = center_x - (BOX_SIZE // 2)
        y1 = center_y - (BOX_SIZE // 2)
        x2 = x1 + BOX_SIZE
        y2 = y1 + BOX_SIZE

        # Draw the box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Display Prediction Text
        cv2.putText(frame, prediction_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if probability_text:
            cv2.putText(frame, probability_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow('Material Identification', frame)

        # 4. Handle User Input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        else:
            # Capture and Predict
            roi = frame[y1:y2, x1:x2]
            
            if roi.size == 0:
                continue

            # Extract features
            features = extract_features_from_image(roi)
            
            if features is not None:
                # Reshape for model (1 sample, N features)
                features_df = pd.DataFrame([features])
                
                # Predict
                try:
                    
                    #pred_class = model.predict(features_df)[0]
                    
                    
                    # Try to get probability if supported
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(features_df)[0]
                        max_prob = np.max(probs)
                        label_index = np.argmax(probs)
                        if max_prob >= SVM_THRESHOLD:
                            prediction_text = f"Prediction: {model.classes_[label_index]}"
                        else:
                            prediction_text = "Prediction: Unknown"
                        probability_text = f"Confidence: {max_prob:.2f}"
                    else:
                        probability_text = ""
                        
                    print(f"{prediction_text} {probability_text}")
                    
                except Exception as e:
                    print(f"Prediction error: {e}")
                    prediction_text = "Error"

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

