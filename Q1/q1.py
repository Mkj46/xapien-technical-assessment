from PIL import Image
import torch
from transformers import AutoModel, AutoTokenizer
import json
from pathlib import Path

# --------------------------------------------------
# Helper Functions
# --------------------------------------------------

def extract_json(text):
    start = text.find("{")
    end = text.rfind("}") + 1

    if start == -1 or end == 0:
        raise ValueError("No JSON object found.")

    return text[start:end]


def analyze_image(image, prompt):
    with torch.inference_mode():
        response = model.chat(
            image=image,
            msgs=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            tokenizer=tokenizer,
        )

    return json.loads(extract_json(response))


# --------------------------------------------------
# Load Model
# --------------------------------------------------

MODEL_NAME = "openbmb/MiniCPM-V-2_6"

model = None
tokenizer = None


def load_model():
    global model, tokenizer

    if model is None:
        print("Loading tokenizer...")

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True
        )

        print("Loading model...")

        model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=torch.float16
        ).eval()

        print("✅ Model Loaded Successfully")

print("✅ Model Loaded Successfully")

# --------------------------------------------------
# Dataset Paths
# --------------------------------------------------

BASE_DIR = Path("/home/tinkerspace/minicpm_clean/V5/sample_files")

PERSON_DIR = BASE_DIR / "test_pairs/person"
GARMENT_DIR = BASE_DIR / "test_pairs/garment"
EDGE_CASE_DIR = BASE_DIR / "edge_cases"

OUTPUT_DIR = Path("outputs")

PAIR_OUTPUT_DIR = OUTPUT_DIR / "pairs"
EDGE_OUTPUT_DIR = OUTPUT_DIR / "edge_cases"

PAIR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EDGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Prompts
# --------------------------------------------------

person_prompt = """
You are a computer vision assistant.

Analyze ONLY the person.

Return ONLY valid JSON.

{
    "pose_category":"",
    "upper_body_visible":true,
    "lower_body_visible":true
}

Rules:

pose_category must be exactly one of

front-facing
side
seated

Return ONLY JSON.
"""

garment_prompt = """
You are a fashion expert.

Analyze ONLY the garment.

Return ONLY valid JSON.

{
    "type":"",
    "sleeve_length":"",
    "neckline":"",
    "primary_color":"",
    "pattern":"",
    "confidence_notes":""
}

Rules

type examples

t-shirt
shirt
tank top
hoodie
sweater
blouse
jacket
dress

sleeve_length

sleeveless
short
half
three-quarter
long

neckline

crew
round
v-neck
collar
scoop
square

pattern

solid
graphic print
striped
checked
floral
plain

confidence_notes should contain one short sentence explaining any uncertainty if present.
Return ONLY JSON.
"""

def analyze_uploaded_images(person_image_path, garment_image_path):
    load_model()
    model.to("cuda")
    torch.cuda.empty_cache()

    person_image = Image.open(person_image_path).convert("RGB")
    garment_image = Image.open(garment_image_path).convert("RGB")

    person_attributes = analyze_image(person_image, person_prompt)
    garment_attributes = analyze_image(garment_image, garment_prompt)

    confidence_notes = garment_attributes.pop(
        "confidence_notes",
        "No significant uncertainty."
    )
    model.to("cpu")

    import gc

    gc.collect()
    torch.cuda.empty_cache()

    return {
        "garment_attributes": garment_attributes,
        "person_attributes": person_attributes,
        "confidence_notes": confidence_notes,
    }

if __name__ == "__main__":

    print("\nProcessing Test Pairs...\n")

    person_images = sorted(PERSON_DIR.glob("*"))
    garment_images = sorted(GARMENT_DIR.glob("*"))

    for person_path, garment_path in zip(person_images, garment_images):

        print(f"{person_path.name}  <-->  {garment_path.name}")

        person_image = Image.open(person_path).convert("RGB")
        garment_image = Image.open(garment_path).convert("RGB")

        person_attributes = analyze_image(person_image, person_prompt)

        garment_attributes = analyze_image(garment_image, garment_prompt)

        confidence_notes = garment_attributes.pop(
            "confidence_notes",
            "No significant uncertainty."
        )

        output = {
            "person_image": person_path.name,
            "garment_image": garment_path.name,
            "garment_attributes": garment_attributes,
            "person_attributes": person_attributes,
            "model_used": "MiniCPM-V-2.6",
            "confidence_notes": confidence_notes
        }

        output_file = PAIR_OUTPUT_DIR / f"{person_path.stem}.json"

        with open(output_file, "w") as f:
            json.dump(output, f, indent=4)

        print(f"Saved -> {output_file}")

    # --------------------------------------------------
    # Process Edge Cases
    # --------------------------------------------------

    print("\nProcessing Edge Cases...\n")

    edge_images = [
        "person_side_pose.jpg",
        "person_seated.jpg",
        "person_crossed_arms.jpg"
    ]

    for image_name in edge_images:

        image_path = EDGE_CASE_DIR / image_name

        print(image_name)

        image = Image.open(image_path).convert("RGB")

        person_attributes = analyze_image(image, person_prompt)

        output = {
            "person_image": image_name,
            "person_attributes": person_attributes,
            "model_used": "MiniCPM-V-2.6"
        }

        output_file = EDGE_OUTPUT_DIR / f"{image_path.stem}.json"

        with open(output_file, "w") as f:
            json.dump(output, f, indent=4)

        print(f"Saved -> {output_file}")

    print("\n✅ All outputs generated successfully!")