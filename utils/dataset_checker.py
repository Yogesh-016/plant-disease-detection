"""
Dataset Structure Checker
Run this BEFORE training to verify your PlantVillage dataset is correctly set up.

Usage:
    python utils/dataset_checker.py
"""

import os
from pathlib import Path
from PIL import Image
import random

# ── Expected 38 class names (exact folder names) ────────────────
EXPECTED_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def check_dataset(data_dir: str = "data/plantvillage-dataset/color"):
    print("\n" + "="*60)
    print("  🔍 PlantVillage Dataset Checker")
    print("="*60)

    path = Path(data_dir)

    # 1. Directory exists?
    if not path.exists():
        print(f"\n  ❌ Directory not found: {data_dir}")
        print("""
  Fix:
    1. Download from Kaggle:
       kaggle datasets download -d abdallahalidev/plantvillage-dataset
    2. Extract: unzip plantvillage-dataset.zip -d data/
    3. Make sure path is: data/plantvillage-dataset/color/
        """)
        return False

    print(f"\n  ✅ Directory found: {data_dir}")

    # 2. Count sub-folders
    found_dirs = [d.name for d in sorted(path.iterdir()) if d.is_dir()]
    print(f"  📁 Sub-folders found : {len(found_dirs)}  (expected 38)")

    # 3. Check missing classes
    missing = [c for c in EXPECTED_CLASSES if c not in found_dirs]
    extra   = [d for d in found_dirs if d not in EXPECTED_CLASSES]

    if missing:
        print(f"\n  ⚠️  Missing classes ({len(missing)}):")
        for m in missing:
            print(f"       - {m}")
    else:
        print(f"  ✅ All 38 expected classes found")

    if extra:
        print(f"\n  ℹ️  Extra folders found ({len(extra)}) — will be included as additional classes:")
        for e in extra:
            print(f"       + {e}")

    # 4. Image counts per class
    print(f"\n  📊 Image counts per class:")
    total = 0
    issues = []
    for cls in EXPECTED_CLASSES:
        cls_path = path / cls
        if not cls_path.exists():
            continue
        imgs = list(cls_path.glob("*.jpg")) + list(cls_path.glob("*.JPG")) + list(cls_path.glob("*.png"))
        count = len(imgs)
        total += count
        flag = "  ⚠️ " if count < 100 else "  ✅"
        print(f"     {flag} {cls:55s} {count:5,} images")
        if count < 100:
            issues.append(cls)

    print(f"\n  Total images : {total:,}")

    # 5. Random image integrity check
    print(f"\n  🖼️  Checking 5 random images for corruption...")
    all_imgs = list(path.glob("*/*.jpg"))
    sample   = random.sample(all_imgs, min(5, len(all_imgs)))
    corrupt  = 0
    for img_path in sample:
        try:
            img = Image.open(img_path).convert("RGB")
            _ = img.size
        except Exception as e:
            print(f"     ❌ Corrupt: {img_path.name} — {e}")
            corrupt += 1
    if corrupt == 0:
        print(f"     ✅ All sample images OK")

    # 6. Final verdict
    print("\n" + "="*60)
    if len(found_dirs) >= 38 and not missing and corrupt == 0:
        print("  🎉 Dataset is READY for training!")
        print(f"\n  Next step:")
        print(f"     python src/train.py")
    else:
        print("  ⚠️  Please fix the issues above before training.")
    print("="*60 + "\n")

    return len(found_dirs) == 38 and not missing


if __name__ == "__main__":
    check_dataset()
