import os
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

for split in ["train", "test"]:
    split_dir = os.path.join(PROJECT_ROOT, "dataset", split)
    for category in CATEGORIES:
        folder = os.path.join(split_dir, category)
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            try:
                img = Image.open(fpath)
                img.verify()
            except Exception:
                print(f"Removing bad file: {fpath}")
                os.remove(fpath)
                