"""
Dataset Generation Script

This script reorganizes a classification dataset from a flat structure into a train/val/test split
structure suitable for YOLO classification training.

Input structure:
    dataset/
        Class1/
            image1.jpg
            image2.jpg
            ...
        Class2/
            image1.jpg
            ...

Output structure:
    dataset/
        train/
            Class1/
            Class2/
        val/
            Class1/
            Class2/
        test/
            Class1/
            Class2/
        data.yaml

The script:
1. Detects all class folders (excluding train/val/test)
2. Randomly shuffles images in each class
3. Splits images into train (80%), val (10%), and test (10%) sets
4. Moves images into the appropriate train/val/test subdirectories
5. Creates a data.yaml file in YOLO format with class mappings
"""

import os
import shutil
import random
import yaml

# --------------------------------------------
# CONFIG
# --------------------------------------------
DATASET_PATH = "/Users/emma/facultad/pps/fine-tuning/datasets/model-classification-2-big"  # <-- change this
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

IMAGE_EXT = (".jpg")


# --------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def move_images(src_dir, dest_dir):
    ensure_dir(dest_dir)
    for f in os.listdir(src_dir):
        if f.endswith(IMAGE_EXT):
            shutil.move(os.path.join(src_dir, f), os.path.join(dest_dir, f))


# --------------------------------------------
# MAIN PROCESS
# --------------------------------------------
def reorganize_dataset(base_path):

    # 1. Get class names (directories)
    classes = sorted([
        d for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d))
        and d not in ["train", "val", "test"]
    ])

    print("Classes detected:", classes)

    # 2. Create new folders
    for split in ["train", "val", "test"]:
        for cls in classes:
            ensure_dir(os.path.join(base_path, split, cls))

    # 3. Process each class folder
    for cls in classes:
        cls_dir = os.path.join(base_path, cls)
        images = [f for f in os.listdir(cls_dir) if f.endswith(IMAGE_EXT)]

        random.shuffle(images)

        total = len(images)
        n_train = int(total * TRAIN_SPLIT)
        n_val = int(total * VAL_SPLIT)
        n_test = total - n_train - n_val

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train+n_val]
        test_imgs = images[n_train+n_val:]

        print(f"\nProcessing class '{cls}':")
        print(f"  Total: {total}, Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

        # Move files
        for f in train_imgs:
            shutil.move(os.path.join(cls_dir, f),
                        os.path.join(base_path, "train", cls, f))

        for f in val_imgs:
            shutil.move(os.path.join(cls_dir, f),
                        os.path.join(base_path, "val", cls, f))

        for f in test_imgs:
            shutil.move(os.path.join(cls_dir, f),
                        os.path.join(base_path, "test", cls, f))

        # Remove empty original folder
        os.rmdir(cls_dir)

    # 4. Create data.yaml
    yaml_path = os.path.join(base_path, "data.yaml")
    data_yaml = {
        "path": base_path,
        "train": "train",
        "val": "val",
        "test": "test",
        "names": {i: cls for i, cls in enumerate(classes)}
    }

    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"\nDataset reorganized successfully!")
    print(f"YAML saved to: {yaml_path}")


# --------------------------------------------
# RUN
# --------------------------------------------
if __name__ == "__main__":
    reorganize_dataset(DATASET_PATH)
