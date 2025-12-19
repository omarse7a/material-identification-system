import cv2
import os
import numpy as np
import joblib
import pandas as pd
from preprocessing.feature_extraction.deep_feature_extractor import DeepFeatureExtractor as de

BOX_SIZE = 270
SVM_PATH = 'models/best_svm.pkl'
KNN_PATH = 'models/best_knn.pkl'
DE = de()
MODEL = None
def load_model(choice):
    
    if choice == 1:
        MODEL_PATH = SVM_PATH
    elif choice == 2:
        MODEL_PATH = KNN_PATH

    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}...")
        return joblib.load(MODEL_PATH)
    else:
        print("Error: No model found in 'models/' directory.")
        return None

def extract_features_from_image(img):
    """
    Extracts features directly from an image array (ROI).
    """
    return DE.extract_single(img)
    

SVM_THRESHOLD = 0.5
KNN_THRESHOLD = 0.5


def main():
    # 1. Load Model
    model = load_model(2)
    if model is None:
        return

    # 2. Start Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera started.")
    print("Press 'q' to quit.")

    prediction_text = "Ready"
    probability_text = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # 3. Define the box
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
                    # KNN Distance-based Rejection
                    if hasattr(model, 'named_steps') and 'knn' in model.named_steps:
                        # 1. Transform features manually for kneighbors
                        X_transformed = model.named_steps['scaler'].transform(features_df)
                        if 'pca' in model.named_steps:
                            X_transformed = model.named_steps['pca'].transform(X_transformed)
                        
                        # 2. Get distances
                        knn_clf = model.named_steps['knn']
                        distances, _ = knn_clf.kneighbors(X_transformed)
                        
                        # 3. Average distance
                        avg_dist = np.mean(distances, axis=1)[0]
                        
                        # 4. Predict
                        pred_class = model.predict(features_df)[0]
                        
                        if avg_dist <= KNN_THRESHOLD:
                            prediction_text = f"Prediction: {pred_class}"
                        else:
                            prediction_text = "Prediction: Unknown"
                        probability_text = f"Dist: {avg_dist:.2f}"

                    elif hasattr(model, "predict_proba"):
                        probs = model.predict_proba(features_df)[0]
                        max_prob = np.max(probs)
                        label_index = np.argmax(probs)
                        if max_prob >= SVM_THRESHOLD:
                            prediction_text = f"Prediction: {model.classes_[label_index]}"
                        else:
                            prediction_text = "Prediction: Unknown"
                        probability_text = f"Confidence: {max_prob:.2f}"
                    else:
                        pred_class = model.predict(features_df)[0]
                        prediction_text = f"Prediction: {pred_class}"
                        probability_text = ""
                        
                    print(f"{prediction_text} {probability_text}")
                    
                except Exception as e:
                    print(f"Prediction error: {e}")
                    prediction_text = "Error"

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

