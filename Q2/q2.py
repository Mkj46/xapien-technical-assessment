import os
import sys
from pathlib import Path
from PIL import Image
from rembg import remove
import tempfile
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CATVTON_DIR = PROJECT_ROOT / "CatVTON"

sys.path.insert(0, str(CATVTON_DIR))

from huggingface_hub import snapshot_download
from model.cloth_masker import AutoMasker

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).parent

PERSON_DIR = BASE_DIR / "input" / "person"
EDGE_DIR = BASE_DIR / "input" / "edge_cases"

OUTPUT_DIR = BASE_DIR / "output"

PARSING_DIR = OUTPUT_DIR / "parsing_maps"
MASK_DIR = OUTPUT_DIR / "garment_masks"
AGNOSTIC_DIR = OUTPUT_DIR / "agnostic"

GARMENT_DIR = BASE_DIR / "input" / "garment"
GARMENT_OUTPUT_DIR = OUTPUT_DIR / "garment_segmented"

EDGE_PARSING_DIR = OUTPUT_DIR / "edge_cases" / "parsing_maps"
EDGE_MASK_DIR = OUTPUT_DIR / "edge_cases" / "garment_masks"
EDGE_AGNOSTIC_DIR = OUTPUT_DIR / "edge_cases" / "agnostic"

PARSING_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)
AGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)
GARMENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EDGE_PARSING_DIR.mkdir(parents=True, exist_ok=True)
EDGE_MASK_DIR.mkdir(parents=True, exist_ok=True)
EDGE_AGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Download checkpoints
# -----------------------------
print("Downloading/loading CatVTON checkpoints...")

automasker = None
repo_path = None


def load_automasker():
    global automasker, repo_path

    if automasker is None:
        print("Downloading/loading CatVTON checkpoints...")

        repo_path = snapshot_download(
            repo_id="zhengchong/CatVTON"
        )

        print("Checkpoint location:")
        print(repo_path)

        print("Loading AutoMasker...")

        automasker = AutoMasker(
            densepose_ckpt=os.path.join(repo_path, "DensePose"),
            schp_ckpt=os.path.join(repo_path, "SCHP"),
            device="cuda",
        )

        print("AutoMasker loaded.\n")

def preprocess_uploaded_images(person_image_path, garment_image_path):
    load_automasker()
    """
    Preprocess a single uploaded person and garment image.
    Returns paths to the generated files.
    """
    person_image_path = Path(person_image_path)
    garment_image_path = Path(garment_image_path)

    print("Garment image path:", garment_image_path)
    print("Garment suffix:", garment_image_path.suffix)
    
    print("Person image path:", person_image_path)
    print("Person suffix:", person_image_path.suffix)
    temp_dir = OUTPUT_DIR / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Process person image


# Ensure the image has a valid extension for AutoMasker
    person = Image.open(person_image_path).convert("RGB")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        person.save(tmp.name)
        temp_person_path = tmp.name

    result = automasker(temp_person_path, mask_type="upper")
    mask_path = temp_dir / "mask.png"
    agnostic_path = temp_dir / "agnostic.png"

    result["mask"].save(mask_path)

    original = Image.open(person_image_path).convert("RGB")
    mask = result["mask"].convert("L")

    agnostic = original.copy()
    agnostic.paste((128, 128, 128), mask=mask)
    agnostic.save(agnostic_path)

    # Segment garment
    garment = Image.open(garment_image_path).convert("RGBA")
    segmented = remove(garment)

    garment_output = temp_dir / "garment.png"
    segmented.save(garment_output)

    return {
        "mask": mask_path,
        "agnostic": agnostic_path,
        "garment": garment_output,
    }

if __name__ == "__main__":

    # -----------------------------
    # Process ALL images
    # -----------------------------
    images = sorted(PERSON_DIR.glob("*"))

    if len(images) == 0:
        raise Exception("No images found.")

    print(f"Found {len(images)} images.\n")

    for image_path in images:

        print(f"Processing {image_path.name}")

        try:
            result = automasker(str(image_path), mask_type="upper")

            # Save garment mask
            result["mask"].save(
                MASK_DIR / f"{image_path.stem}_mask.png"
            )

            # Save parsing maps
            result["schp_lip"].save(
                PARSING_DIR / f"{image_path.stem}_lip.png"
            )

            result["schp_atr"].save(
                PARSING_DIR / f"{image_path.stem}_atr.png"
            )
                    # Create agnostic image
            original = Image.open(image_path).convert("RGB")

            mask = result["mask"].convert("L")

            agnostic = original.copy()

            # Replace the masked clothing region with gray
            agnostic.paste((128, 128, 128), mask=mask)

            agnostic.save(
                AGNOSTIC_DIR / f"{image_path.stem}_agnostic.png"
            )
            print("✓ Success")

        except Exception as e:
            print(f"✗ Failed: {e}")

    print("\nAll images processed successfully.")

    # -----------------------------
    # Process edge case images
    # -----------------------------
    print("\nProcessing edge case images...\n")

    edge_images = sorted(EDGE_DIR.glob("*"))

    for image_path in edge_images:

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        print(f"Processing {image_path.name}")

        try:
            result = automasker(str(image_path), mask_type="upper")

            # Save garment mask
            result["mask"].save(
                EDGE_MASK_DIR / f"{image_path.stem}_mask.png"
            )

            # Save parsing maps
            result["schp_lip"].save(
                EDGE_PARSING_DIR / f"{image_path.stem}_lip.png"
            )

            result["schp_atr"].save(
                EDGE_PARSING_DIR / f"{image_path.stem}_atr.png"
            )

            # Create agnostic image
            original = Image.open(image_path).convert("RGB")
            mask = result["mask"].convert("L")

            agnostic = original.copy()
            agnostic.paste((128, 128, 128), mask=mask)

            agnostic.save(
                EDGE_AGNOSTIC_DIR / f"{image_path.stem}_agnostic.png"
            )

            print("✓ Success")

        except Exception as e:
            print(f"✗ Failed: {e}")

    print("\nFinished processing edge case images.")

    # -----------------------------
    # Segment garment product images
    # -----------------------------
    print("\nSegmenting garment product images...\n")

    garment_images = sorted(GARMENT_DIR.glob("*"))

    for garment_path in garment_images:

        if garment_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        print(f"Processing {garment_path.name}")

        try:
            image = Image.open(garment_path).convert("RGBA")

            segmented = remove(image)

            output_path = (
                GARMENT_OUTPUT_DIR /
                f"{garment_path.stem}.png"
            )

            segmented.save(output_path)

            print("✓ Success")

        except Exception as e:
            print(f"✗ Failed: {e}")

    print("\nFinished garment segmentation.")