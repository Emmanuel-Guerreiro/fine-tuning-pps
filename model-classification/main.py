from ultralytics import YOLO
import subprocess
import time
import webbrowser
import os
import cv2
import glob
from datetime import datetime

# -----------------------------
# HARD-CODED CONFIG
# -----------------------------
BASE_DIR = "/Users/emma/facultad/pps/fine-tuning/datasets/model-classification-2-big"                                 # Base directory containing data.yaml, train/, val/, test/
MODEL_WEIGHTS = "yolo11n-cls.pt"             # YOLOv11 classification weights
EPOCHS = 15
BATCH_SIZE = 32
PROJECT_NAME = "yolo11_cls_finetune"
RUN_NAME = f"model-classification-2-big-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"

# -----------------------------
# IMAGE SIZE EXTRACTION
# -----------------------------
def extract_image_size(base_dir):
    """
    Extract image dimensions from a sample image in the dataset.
    Searches in train, val, and test directories.
    Returns the average of width and height (or just width if square).
    """
    # Supported image extensions
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    
    # Search in train, val, test directories
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(base_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        # Look for images in any class subdirectory
        for ext in image_extensions:
            pattern = os.path.join(split_dir, '*', ext)
            images = glob.glob(pattern)
            if images:
                # Read the first image found
                img_path = images[0]
                img = cv2.imread(img_path)
                if img is not None:
                    height, width = img.shape[:2]
                    # Use the average dimension (or just width if square)
                    size = int((width + height) / 2)
                    print(f"📐 Extracted image size from {os.path.basename(img_path)}: {width}x{height} → using {size}")
                    return size
    
    # Fallback to default if no images found
    print("⚠️  No images found in dataset, using default size 224")
    return 224


# -----------------------------
# TRAINING
# -----------------------------
def train(base_dir):
    data_yaml = os.path.join(base_dir, "data.yaml")
    
    img_size = extract_image_size(base_dir)
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"data.yaml not found at {data_yaml}")
    
    print("🔧 Loading YOLOv11 classification model...")
    model = YOLO(MODEL_WEIGHTS)

    print("🚀 Starting training...")
    results = model.train(
        data=base_dir,
        epochs=EPOCHS,
        imgsz=img_size,
        batch=BATCH_SIZE,
        project=PROJECT_NAME,
        name=RUN_NAME,
        device="mps",            # Apple Silicon GPU
        verbose=True,
        plots=True,
    )

    print("🎉 Training complete!")
    return results



if __name__ == "__main__":
    train(BASE_DIR)
