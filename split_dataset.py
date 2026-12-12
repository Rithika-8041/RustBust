
from pathlib import Path
import random
import shutil

random.seed(42)

SOURCE = Path(".")
DEST = Path("neu_dataset")

classes = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted_surface",
    "Rolled-in_scale",
    "Scratches"
]

for split in ["train", "val", "test"]:
    for class_name in classes:
        (DEST / split / class_name).mkdir(parents=True, exist_ok=True)

for class_name in classes:
    images = list((SOURCE / class_name).glob("*.bmp"))
    random.shuffle(images)

    train_end = int(len(images) * 0.70)
    val_end = train_end + int(len(images) * 0.15)

    split_images = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in split_images.items():
        for image in files:
            shutil.copy2(
                image,
                DEST / split / class_name / image.name
            )

    print(
        f"{class_name}: "
        f"Train {len(split_images['train'])}, "
        f"Val {len(split_images['val'])}, "
        f"Test {len(split_images['test'])}"
    )

print("\nDataset splitting completed!")
