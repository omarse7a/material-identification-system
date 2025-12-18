import cv2
import joblib
import numpy as np
import pandas as pd
from feature_extraction.features_wrapper import _get_combined_features

MODEL_PATH = "models/svm_model.pkl"
CONFIDENCE_THRESHOLD = 0.4

def main():
        
    # Load Model
    try:
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print("Error: Model files not found. Run train_test.ipynb first.")
        return

    # Open Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Define a Region of Interest (ROI) box where user should place the item
        h, w, _ = frame.shape
        box_size = 270
        x1, y1 = (w - box_size) // 2, (h - box_size) // 2
        x2, y2 = x1 + box_size, y1 + box_size

        # Draw the box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Extract ROI and Features
        roi = frame[y1:y2, x1:x2]
        
        # We need to save ROI temporarily because your feature extractor reads from disk
        # (Or you can modify features_wrapper to accept numpy arrays directly, which is faster)
        temp_filename = "temp_frame.jpg"
        cv2.imwrite(temp_filename, roi)

        try:
            # Extract features (returns a 1D numpy array)
            features = _get_combined_features(temp_filename)

            if features is not None:
                # Reshape for sklearn (1, n_features)
                features_df = pd.DataFrame([features])
                
                # Predict with Rejection (Handling "Unknown")
                # Get probabilities
                probs = model.predict_proba(features_df)[0]
                max_prob = np.max(probs)
                pred_idx = np.argmax(probs)
                
                if max_prob < CONFIDENCE_THRESHOLD:
                    label = "Unknown"
                    color = (0, 0, 255) # Red
                else:
                    label = model.classes_[pred_idx]
                    color = (0, 255, 0) # Green

                # Display Result
                text = f"{label} ({max_prob:.2f})"
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                
        except Exception as e:
            print(f"Prediction Error: {e}")

        cv2.imshow('Material Classifier', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()