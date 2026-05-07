"""
One-shot project setup script.
Run this first after cloning the repo.

Usage:
    python setup.py
"""

import os
import sys
import subprocess
from pathlib import Path


def run(cmd: str, desc: str = ""):
    if desc:
        print(f"\n  ▶ {desc}")
    result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if result.returncode != 0:
        print(f"  ⚠️  Warning: {result.stderr.strip()}")
    else:
        print(f"  ✅ Done")
    return result.returncode == 0


def main():
    print("=" * 55)
    print("  🌿 Plant Disease Detection — Project Setup")
    print("=" * 55)

    # 1. Create all required directories
    dirs = [
        "data/plantvillage-dataset",
        "models",
        "logs/warmup",
        "logs/finetune",
        "outputs",
    ]
    print("\n📁 Creating directories...")
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {d}/")

    # 2. Install dependencies
    print("\n📦 Installing dependencies...")
    run("pip install -r requirements.txt", "pip install -r requirements.txt")

    # 3. Check if dataset exists
    print("\n📂 Checking dataset...")
    data_path = Path("data/plantvillage-dataset/color")
    if data_path.exists() and len(list(data_path.iterdir())) >= 38:
        print(f"   ✅ Dataset found at: {data_path}")
        print(f"   📁 Classes: {len(list(data_path.iterdir()))}")
    else:
        print("""
   ⚠️  Dataset NOT found.

   Please download it manually:

   Option A — Kaggle CLI:
     pip install kaggle
     # Add kaggle.json to ~/.kaggle/
     kaggle datasets download -d abdallahalidev/plantvillage-dataset
     unzip plantvillage-dataset.zip -d data/

   Option B — Browser:
     1. Go to: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
     2. Click Download
     3. Extract to: data/plantvillage-dataset/

   After extraction your structure should be:
     data/plantvillage-dataset/color/Apple__Apple_scab/  ...
        """)

    # 4. Run dataset checker if data exists
    if data_path.exists():
        print("\n🔍 Running dataset checker...")
        run("python utils/dataset_checker.py", "dataset_checker.py")

    # 5. Summary
    print("\n" + "="*55)
    print("  ✅ Setup complete!")
    print("\n  Next steps:")
    if data_path.exists() and len(list(data_path.iterdir())) >= 38:
        print("    1. python src/train.py          ← train the model")
        print("    2. streamlit run app/app.py      ← launch web app")
        print("    3. python src/predict.py <img>   ← predict one image")
    else:
        print("    1. Download the dataset (see above)")
        print("    2. python utils/dataset_checker.py  ← verify dataset")
        print("    3. python src/train.py               ← train the model")
        print("    4. streamlit run app/app.py           ← launch web app")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
