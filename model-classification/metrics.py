import os
import json
import numpy as np
import torch
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from PIL import Image

# ----------------------------------------
# CONFIG
# ----------------------------------------
MODEL_WEIGHTS = "/Users/emma/facultad/pps/fine-tuning/src/model-classification/yolo11_cls_finetune/run12/weights/best.pt"
DATASET_DIR = "/Users/emma/facultad/pps/fine-tuning/datasets/model-classification"
TEST_DIR = os.path.join(DATASET_DIR, "test")
OUTPUT_DIR = "./evaluation_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------
# LOAD MODEL
# ----------------------------------------
print("🔍 Loading model...")
model = YOLO(MODEL_WEIGHTS)

# Load class names (from directory)
class_names = sorted(os.listdir(TEST_DIR))
class_to_id = {cls: i for i, cls in enumerate(class_names)}

print(f"📂 Classes detected: {class_names}")


# ----------------------------------------
# GATHER TEST IMAGES
# ----------------------------------------
test_images = []
test_labels = []

for cls in class_names:
    cls_dir = os.path.join(TEST_DIR, cls)
    if not os.path.isdir(cls_dir):
        continue

    for filename in os.listdir(cls_dir):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            test_images.append(os.path.join(cls_dir, filename))
            test_labels.append(class_to_id[cls])

print(f"🧪 Test samples: {len(test_images)}")


# ----------------------------------------
# RUN INFERENCE
# ----------------------------------------
y_true = []
y_pred_top1 = []
y_pred_top5 = []

print("🚀 Running inference on test set...")

for img_path, gt in tqdm(zip(test_images, test_labels), total=len(test_images)):
    result = model(img_path, verbose=False)[0]

    # Probabilities for all classes
    probs = result.probs.data.cpu().numpy()

    # Top-1 prediction
    top1 = np.argmax(probs)

    # Top-5 prediction
    top5 = np.argsort(probs)[-5:][::-1]

    y_true.append(gt)
    y_pred_top1.append(top1)
    y_pred_top5.append(top5)


# ----------------------------------------
# METRICS
# ----------------------------------------

# Top-1 accuracy
top1_acc = np.mean([1 if p == t else 0 for p, t in zip(y_pred_top1, y_true)])

# Top-5 accuracy
top5_acc = np.mean([1 if t in p5 else 0 for t, p5 in zip(y_true, y_pred_top5)])

print(f"\n🎯 Top-1 Accuracy: {top1_acc:.4f}")
print(f"🎯 Top-5 Accuracy: {top5_acc:.4f}")

# Per-class accuracy
per_class_acc = {}
for cls, cls_id in class_to_id.items():
    indices = [i for i, t in enumerate(y_true) if t == cls_id]
    correct = sum([1 for i in indices if y_pred_top1[i] == cls_id])
    acc = correct / len(indices) if indices else 0
    per_class_acc[cls] = acc

print("\n📊 Per-class Top-1 Accuracy:")
for cls, acc in per_class_acc.items():
    print(f"  - {cls}: {acc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_top1)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=200)
plt.close()


# ----------------------------------------
# SAVE METRICS TO JSON
# ----------------------------------------
metrics = {
    "top1_accuracy": float(top1_acc),
    "top5_accuracy": float(top5_acc),
    "per_class_accuracy": per_class_acc,
}

with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\n📁 Metrics saved to: {OUTPUT_DIR}/metrics.json")
print(f"📁 Confusion Matrix saved to: {OUTPUT_DIR}/confusion_matrix.png")
print("\n✨ Evaluation completed successfully!")
