import subprocess
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Paths
CATVTON_DIR = ROOT / "CatVTON"
DATASET_DIR = ROOT / "Q3" / "dataset" / "vitonhd"
OUTPUT_DIR = ROOT / "Q3" / "outputs"

command = [
    "python",
    str(CATVTON_DIR / "inference.py"),
    "--dataset_name", "vitonhd",
    "--data_root_path", str(DATASET_DIR),
    "--output_dir", str(OUTPUT_DIR),
    "--batch_size", "5",
]

print("Starting CatVTON inference...")
subprocess.run(command, check=True)
print("Inference completed successfully.")