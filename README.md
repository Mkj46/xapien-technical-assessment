# Xapien Innovatus - Software Engineering Intern Technical Assessment

**Candidate:** Madhavkrishna

---

# Overview

This repository contains my solutions for the Xapien Innovatus Software Engineering Intern Technical Assessment.

## Repository Structure

```
Q1/
Q2/
Q3/
requirements.txt
README.md
```

---

# Models Used

| Question | Model |
|----------|-------|
| Q1 | MiniCPM-V-2.6 |
| Q2 | CatVTON AutoMasker |
| Q3 | CatVTON |

---

# Q1 – Garment & Body Understanding

## Model

MiniCPM-V-2.6 (Apache 2.0)

## Why MiniCPM-V-2.6?

MiniCPM-V-2.6 provides strong vision-language understanding while remaining lightweight enough to run on consumer GPUs. It accurately extracts garment attributes and person pose information required for this assignment.

## Features

- Garment type detection
- Sleeve length
- Neckline
- Primary color
- Pattern
- Person pose classification
- Upper/lower body visibility

## Run

```bash
cd Q1
python q1.py
```

## Outputs

Generated JSON outputs are available in:

```
Q1/outputs/
```

---

# Q2 – Human Parsing & Garment Segmentation

## Model

CatVTON AutoMasker

## Description

The preprocessing pipeline generates:

- Human parsing maps
- Agnostic person images
- Garment masks
- Segmented garment images

These outputs are used as preprocessing inputs for the virtual try-on model in Q3.

## Edge Cases Covered

- Hair over shoulders
- Crossed arms
- Sleeveless garments
- Side pose
- Seated pose
- No-person input

## Run

```bash
cd Q2
python q2.py
```

## Outputs

```
Q2/output/
```

---

# Q3 – End-to-End Virtual Try-On

## Model

CatVTON

## Description

The agnostic masks generated in Q2 were reused as preprocessing inputs for CatVTON.

The prepared dataset consists of:

- Person images
- Garment images
- Agnostic masks

CatVTON was then used to generate the final virtual try-on results.

## Run

```bash
python Q3/q3.py
```

## Output

```
Q3/outputs/vitonhd-512/unpaired/
```

---

# GPU / Memory Constraints

The CatVTON model was selected because it is lightweight compared to other open-source virtual try-on models and can run on limited hardware.

During implementation, the following issue was encountered:

- The original CatVTON inference script assumed person images used the `.jpg` extension while locating agnostic masks.
- The provided dataset contained `.png` images.
- This caused a mask loading error during inference.

### Workaround

The inference script was updated to generate mask filenames using:

```python
os.path.splitext(person_img)[0] + "_mask.png"
```

This modification correctly supports `.png` images and allowed successful inference on all five image pairs.

---

# Results

Successfully generated virtual try-on outputs for all five person-garment pairs.

Outputs are available in:

```
Q3/outputs/vitonhd-512/unpaired/
```

---

# Technologies Used

- Python
- PyTorch
- Transformers
- Diffusers
- Hugging Face
- Pillow
- OpenCV
- CatVTON
- MiniCPM-V-2.6

---

# Model Licenses

| Model | License |
|---------|----------|
| MiniCPM-V-2.6 | Apache 2.0 |
| CatVTON | Non-commercial Research License |

---

# Repository

This repository contains:

- Q1 implementation
- Q2 preprocessing pipeline
- Q3 inference pipeline
- Generated outputs
- Documentation
