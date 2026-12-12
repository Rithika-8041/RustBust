
from pathlib import Path
import shutil

# Current dataset folder
ROOT = Path(".")

# Map filename prefixes to class folders
classes = {
    "Cr_": "Crazing",
    "In_": "Inclusion",
    "Pa_": "Patches",
    "PS_": "Pitted_surface",
    "RS_": "Rolled-in_scale",
    "Sc_": "Scratches"
}

# Create class folders
for folder in classes.values():
    (ROOT / folder).mkdir(exist_ok=True)

counts = {folder: 0 for folder in classes.values()}

# Organise images
for image in ROOT.iterdir():

    if not image.is_file():
        continue

    for prefix, folder in classes.items():

        if image.name.startswith(prefix):
            destination = ROOT / folder / image.name

            if not destination.exists():
                shutil.move(str(image), str(destination))
                counts[folder] += 1

            break

# Display results
print("\nDataset organisation completed!")

for folder, count in counts.items():
    print(f"{folder}: {count} images")

print("\nTotal moved:", sum(counts.values()))
