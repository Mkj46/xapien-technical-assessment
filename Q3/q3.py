import subprocess
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Paths
CATVTON_DIR = ROOT / "CatVTON"
DATASET_DIR = ROOT / "Q3" / "dataset" / "vitonhd"
OUTPUT_DIR = ROOT / "Q3" / "outputs"

def run_tryon(dataset_dir, output_dir):
    command = [
        "python",
        str(CATVTON_DIR / "inference.py"),
        "--dataset_name", "vitonhd",
        "--data_root_path", str(dataset_dir),
        "--output_dir", str(output_dir),
        "--batch_size", "1",
    ]

    print("Starting CatVTON inference...")
    subprocess.run(command, check=True)
    print("Inference completed successfully.")

if __name__ == "__main__":
    run_tryon(DATASET_DIR, OUTPUT_DIR)