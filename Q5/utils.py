from pathlib import Path
import shutil
from PIL import Image


def prepare_viton_dataset(person_image, garment_output, mask_image):
    root = Path("Q5/temp_dataset/vitonhd")

    image_dir = root / "test" / "image"
    cloth_dir = root / "test" / "cloth"
    mask_dir = root / "test" / "agnostic-mask"

    image_dir.mkdir(parents=True, exist_ok=True)
    cloth_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # Copy images
    Image.open(person_image).convert("RGB").save(image_dir / "person.png")
    Image.open(garment_output).convert("RGB").save(cloth_dir / "garment.png")

    # CatVTON expects person_mask.png for person.png
    shutil.copy(mask_image, mask_dir / "person_mask.png")

    # Pair file
    with open(root / "test_pairs_unpaired.txt", "w") as f:
        f.write("person.png garment.png\n")

    return root