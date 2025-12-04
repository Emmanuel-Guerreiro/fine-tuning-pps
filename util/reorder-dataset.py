"""
Dataset Reordering Script

This script reorganizes a nested dataset structure into a clean, flat structure.
It copies all .jpg images from an arbitrarily nested folder hierarchy into a
standardized Brand/Model/*.jpg structure.

Input structure (arbitrary nesting):
    source/
        Brand1/
            Model1/
                [nested folders]/
                    image1.jpg
                    image2.jpg
                ...
        Brand2/
            Model2/
                ...

Output structure (flat):
    destination/
        Brand1/
            Model1/
                image1.jpg
                image2.jpg
                ...
        Brand2/
            Model2/
                ...

The script:
1. Walks through the source directory structure
2. For each Brand/Model combination, collects all .jpg images from nested subdirectories
3. Copies images to a flat Brand/Model/ structure
4. Handles filename collisions by appending indices
"""

import os
import shutil

def copy_dataset(source_root, dest_root):
    """
    Build a clean structure:
        dest/Brand/Model/*.jpg
    Copying all jpg images from arbitrary nested structure.
    """

    for brand in sorted(os.listdir(source_root)):
        brand_path = os.path.join(source_root, brand)
        if not os.path.isdir(brand_path):
            continue

        for model in sorted(os.listdir(brand_path)):
            model_path = os.path.join(brand_path, model)
            if not os.path.isdir(model_path):
                continue

            # Destination folder for this brand/model
            dest_model_dir = os.path.join(dest_root, brand, model)
            os.makedirs(dest_model_dir, exist_ok=True)

            print(f"\nProcessing {brand} → {model}")

            img_index = 1
            for root, dirs, files in os.walk(model_path):
                for f in files:
                    if f.lower().endswith(".jpg"):
                        src_file = os.path.join(root, f)

                        # Avoid name collisions
                        dest_name = f
                        dest_file = os.path.join(dest_model_dir, dest_name)

                        if os.path.exists(dest_file):
                            name, ext = os.path.splitext(f)
                            dest_name = f"{name}_{img_index}{ext}"
                            dest_file = os.path.join(dest_model_dir, dest_name)
                            img_index += 1

                        shutil.copy2(src_file, dest_file)
                        print(f"   Copied → {dest_file}")

    print("\nDone copying dataset! 🚀")


# -------- RUN --------
if __name__ == "__main__":
    SOURCE = "/path/to/original/dataset"  # Folder containing the Brand directories
    DEST   = "/path/to/new/structured/dataset"

    copy_dataset(SOURCE, DEST)
