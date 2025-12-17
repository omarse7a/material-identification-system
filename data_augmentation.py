import cv2
import os
import random
from glob import glob

SRC_DIR = "data/dataset"
OUT_DIR = "data/augmented_data"
TARGET = 500

def augment_image(image):
    """
    Applies random transformations to a single image.
    This covers: Rotation, Flipping, Lighting, and Scaling.
    """
    h, w = image.shape[:2]
    
    # random flip or none
    if random.random() < 0.5:
        flip_code = random.choice([0, 1, -1]) # 0: Vertical, 1: Horizontal, -1: Both
        image = cv2.flip(image, flip_code)

    # random rotation (between -30 and 30 degrees)
    angle = random.uniform(-30, 30)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    image = cv2.warpAffine(image, M, (w, h))

    # random brightness and contrast
    alpha = random.uniform(0.6, 1.4) # controls contrast (1.0-1.5)
    beta = random.uniform(-50, 50)  # controls brightness
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    
    # random zoom then resize and crop
    if random.random() < 0.5:
        zoom_factor = random.uniform(0.8, 1.0)
        crop_h, crop_w = int(h * zoom_factor), int(w * zoom_factor)
        
        # center crop
        start_y = (h - crop_h) // 2
        start_x = (w - crop_w) // 2

        image = image[start_y:start_y+crop_h, start_x:start_x+crop_w]
        image = cv2.resize(image, (w, h))
        
    return image

if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
for class_name in classes:
    class_src_path = os.path.join(SRC_DIR, class_name)
    class_out_path = os.path.join(OUT_DIR, class_name)
    
    if not os.path.exists(class_out_path):
        os.makedirs(class_out_path)
    
    # get existing images file paths
    images = glob(os.path.join(class_src_path, "*"))
    current_count = 0
    
    # copy original images to the new folder first
    for img_path in images:
        img = cv2.imread(img_path)
        if img is not None:
            filename = os.path.basename(img_path)
            cv2.imwrite(os.path.join(class_out_path, filename), img)
            current_count += 1
        
    print(f"Found {current_count} original non-corrupted images.")        
    # augment if we are below target
    if current_count < TARGET:
        needed = TARGET - current_count
        i=0
        while i < needed:
            # pick a random original image to base the fake one on
            random_img_path = random.choice(images)
            original_img = cv2.imread(random_img_path)
            
            if original_img is not None:
                aug_img = augment_image(original_img)
                new_filename = f"aug_{i}_{os.path.basename(random_img_path)}"
                cv2.imwrite(os.path.join(class_out_path, new_filename), aug_img)
                i += 1
    
    print(f"Done. Total {class_name} images: {len(os.listdir(class_out_path))}")