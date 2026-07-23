import csv
from pathlib import Path

import cv2
import torch
import open_clip
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from transformers import AutoModel, AutoTokenizer
import json

# Project paths
ROOT = Path(__file__).resolve().parent.parent

PERSON_DIR = ROOT / "Q3" / "dataset" / "vitonhd" / "test" / "image"
GARMENT_DIR = ROOT / "Q3" / "dataset" / "vitonhd" / "test" / "cloth"
OUTPUT_DIR = ROOT / "Q3" / "outputs" / "vitonhd-512" / "unpaired"

CSV_FILE = ROOT / "Q4" / "evaluation_template_q4.csv"

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# OpenCLIP model
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)
model = model.to(device)
model.eval()

# -----------------------------
# MiniCPM-V Model
# -----------------------------

MODEL_NAME = "openbmb/MiniCPM-V-2_6"

print("Loading MiniCPM-V...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

vlm = AutoModel.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="cuda"
).eval()

def garment_fidelity_score(garment_path, output_path):
    garment = preprocess(Image.open(garment_path).convert("RGB")).unsqueeze(0).to(device)
    output = preprocess(Image.open(output_path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        garment_features = model.encode_image(garment)
        output_features = model.encode_image(output)

        garment_features /= garment_features.norm(dim=-1, keepdim=True)
        output_features /= output_features.norm(dim=-1, keepdim=True)

        similarity = (garment_features @ output_features.T).item()

    return round(similarity * 100, 2)

def identity_preservation_score(person_path, output_path):
    person = cv2.imread(str(person_path), cv2.IMREAD_GRAYSCALE)
    output = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)

    output = cv2.resize(output, (person.shape[1], person.shape[0]))

    score = ssim(person, output)

    return round(score * 100, 2)

def extract_json(text):
    start = text.find("{")
    end = text.rfind("}") + 1

    if start == -1 or end == 0:
        raise ValueError("No JSON object found.")

    return text[start:end]

def vlm_judge(output_path):
    image = Image.open(output_path).convert("RGB")

    prompt = """
You are evaluating a virtual try-on result.

Score the image on:
1. Fit realism
2. Garment fidelity
3. Texture transfer
4. Visual artifacts

Return ONLY valid JSON in this format:

{
    "score": 8,
    "reason": "Short explanation."
}
"""

    with torch.inference_mode():
        response = vlm.chat(
            image=image,
            msgs=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            tokenizer=tokenizer,
        )

    result = json.loads(extract_json(response))

    return result["score"], result["reason"]

rows = []

pairs_file = ROOT / "Q3" / "dataset" / "vitonhd" / "test_pairs_unpaired.txt"

with open(pairs_file, "r") as f:
    pairs = [line.strip().split() for line in f if line.strip()]

for person_name, garment_name in pairs:
    pair_id = Path(person_name).stem

    person_path = PERSON_DIR / person_name
    garment_path = GARMENT_DIR / garment_name
    output_path = OUTPUT_DIR / person_name

    print(f"Evaluating {pair_id}...")

    garment_score = garment_fidelity_score(
        garment_path,
        output_path
    )

    identity_score = identity_preservation_score(
        person_path,
        output_path
    )

    vlm_score, reason = vlm_judge(output_path)

    rows.append([
        pair_id,
        garment_score,
        identity_score,
        vlm_score,
        reason
    ])

with open(CSV_FILE, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "pair_id",
        "garment_fidelity",
        "identity_preservation",
        "vlm_judge_score",
        "reason"
    ])

    writer.writerows(rows)

print(f"\nResults saved to {CSV_FILE}")