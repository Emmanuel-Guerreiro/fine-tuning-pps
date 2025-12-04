"""
YAML Generation Script

This script generates a data.yaml file for a YOLO classification dataset that already
has the train/val/test split structure.

Input structure (expected):
    dataset/
        train/
            Class1/
                image1.jpg
                image2.jpg
                ...
            Class2/
                ...
        val/
            Class1/
            Class2/
        test/
            Class1/
            Class2/

Output:
    dataset/
        data.yaml

The script:
1. Scans the train/val/test directories to detect all class folders
2. Creates a data.yaml file in YOLO format with:
   - path: absolute path to the dataset
   - train/val/test: relative paths to split directories
   - names: dictionary mapping class indices to class names
"""

import os
import yaml

# --------------------------------------------
# CONFIG
# --------------------------------------------
DATASET_PATH = "/Users/emma/facultad/pps/fine-tuning/datasets/model-classification-2-big"  # <-- change this


# --------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------
def get_classes_from_split(base_path, split_name):
    """Get all class directories from a split (train/val/test)."""
    split_path = os.path.join(base_path, split_name)
    if not os.path.isdir(split_path):
        return []
    
    classes = sorted([
        d for d in os.listdir(split_path)
        if os.path.isdir(os.path.join(split_path, d))
    ])
    return classes


def get_all_classes(base_path):
    """Get all unique classes from train/val/test directories."""
    all_classes = set()
    
    for split in ["train", "val", "test"]:
        classes = get_classes_from_split(base_path, split)
        all_classes.update(classes)
    
    return sorted(list(all_classes))


# --------------------------------------------
# MAIN PROCESS
# --------------------------------------------
def generate_yaml(dataset_path):
    """Generate data.yaml file for an existing train/val/test dataset."""
    
    # Validate dataset path
    if not os.path.isdir(dataset_path):
        raise ValueError(f"Dataset path does not exist: {dataset_path}")
    
    # Get all classes from train/val/test directories
    classes = get_all_classes(dataset_path)
    
    if not classes:
        raise ValueError("No classes found in train/val/test directories. "
                        "Make sure the dataset has the correct structure.")
    
    print(f"Found {len(classes)} classes:")
    for i, cls in enumerate(classes):
        print(f"  {i}: {cls}")
    
    # Count images per split for each class
    print("\nImage counts per split:")
    for cls in classes:
        train_count = len([f for f in os.listdir(os.path.join(dataset_path, "train", cls)) 
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(os.path.join(dataset_path, "train", cls)) else 0
        val_count = len([f for f in os.listdir(os.path.join(dataset_path, "val", cls)) 
                        if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(os.path.join(dataset_path, "val", cls)) else 0
        test_count = len([f for f in os.listdir(os.path.join(dataset_path, "test", cls)) 
                         if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(os.path.join(dataset_path, "test", cls)) else 0
        print(f"  {cls}: train={train_count}, val={val_count}, test={test_count}")
    
    # Create data.yaml structure
    yaml_path = os.path.join(dataset_path, "data.yaml")
    data_yaml = {
        "path": dataset_path,
        "train": "train",
        "val": "val",
        "test": "test",
        "names": {i: cls for i, cls in enumerate(classes)}
    }
    
    # Write YAML file
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    
    print(f"\n✓ data.yaml generated successfully!")
    print(f"  Saved to: {yaml_path}")
    print(f"  Total classes: {len(classes)}")


# --------------------------------------------
# RUN
# --------------------------------------------
if __name__ == "__main__":
    generate_yaml(DATASET_PATH)

