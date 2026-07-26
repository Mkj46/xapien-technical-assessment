# Mini Virtual Try-On Assessment

**Candidate:** Madhavkrishna J  
**Email:** madhav46krishna@gmail.com  
**GitHub:** https://github.com/Mkj46/xapien-technical-assessment  
**Demo Video:** https://drive.google.com/file/d/1PqNI3lfKvrivcxjUObGOAo9UBO1SqT4U/view?usp=drive_link

---

# Project Overview

This project implements an end-to-end AI-powered virtual try-on pipeline as part of the Xapien Technical Assessment.

The pipeline consists of five independent tasks that work together to generate realistic virtual try-on results and automatically evaluate their quality.

The application:

- Accepts a person image and a garment image.
- Extracts structured garment and person attributes.
- Generates human parsing and garment masks.
- Performs virtual try-on using CatVTON.
- Evaluates the generated image using multiple metrics.
- Presents everything through an interactive Gradio interface.

The application also performs input validation by:

- Rejecting images without a person.
- Warning users when side or seated poses are detected.
- Attempting to reject images containing multiple people.

---

# Project Structure

```
.
├── Q1/
├── Q2/
├── Q3/
├── Q4/
├── Q5/
├── CatVTON/
├── requirements.txt
└── README.md
```

---

# Processing Pipeline

```
Person Image
      │
      ▼
Q1 → Person & Garment Understanding
      │
      ▼
Q2 → Human Parsing & Mask Generation
      │
      ▼
Q3 → CatVTON Virtual Try-On
      │
      ▼
Q4 → Automated Evaluation
      │
      ▼
Q5 → Gradio Interface
```

---

# Requirements

- Python 3.10+
- CUDA-enabled GPU (recommended)
- PyTorch
- Hugging Face Account (for downloading models)

---

# Installation

Clone the repository.

```bash
git clone https://github.com/Mkj46/xapien-technical-assessment.git
cd xapien-technical-assessment
```

Create a virtual environment.

```bash
python -m venv venv
```

Activate the environment.

### Linux / macOS

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# Running the Application

Launch the Gradio application.

```bash
python Q5/app.py
```

Open the URL displayed in the terminal (typically `http://127.0.0.1:7860`).

---

# Q1 – Garment & Person Understanding

## Model

**MiniCPM-V-2.6**

### Why MiniCPM-V?

MiniCPM-V-2.6 is an open-source Vision Language Model capable of extracting structured information directly from images while remaining lightweight enough to run on a single GPU.

It is used for understanding both the garment image and the uploaded person image.

### Outputs

### Garment Attributes

- Garment type
- Sleeve length
- Neckline
- Primary color
- Pattern

### Person Attributes

- Person detection
- Person count
- Multiple-person detection
- Pose classification
- Upper body visibility
- Lower body visibility

### License

Apache 2.0

---

# Q2 – Human Parsing & Segmentation

## Models Used

- CatVTON AutoMasker
- SCHP
- DensePose
- rembg

### Pipeline

- Human parsing using SCHP
- DensePose estimation
- Automatic clothing mask generation
- Agnostic person image generation
- Garment background removal using rembg

### Output

- Parsed human image
- Agnostic image
- Garment mask
- Garment image with transparent background

### Licenses

- CatVTON – Research License
- rembg – MIT License

---

# Q3 – Virtual Try-On

## Model

CatVTON

### Pipeline

1. Receive the preprocessed person image and garment image from Q2.
2. Generate the clothing transfer using CatVTON.
3. Produce the final virtual try-on image.

### Output

Generated virtual try-on image.

---

# Q4 – Automated Evaluation

The generated try-on result is evaluated using three complementary metrics.

## Garment Fidelity

OpenCLIP cosine similarity between the generated garment region and the input garment image.

## Identity Preservation

OpenCLIP cosine similarity between the original person image and the generated try-on result.

## VLM Judge

MiniCPM-V-2.6 performs qualitative evaluation of the generated image based on:

- Garment correctness
- Fit realism
- Texture preservation
- Visual artifacts

The VLM returns:

- Score (0–10)
- Short explanation

---

# Q5 – Interactive Gradio Application

The Gradio application integrates all previous tasks into a single user interface.

## Workflow

```
Upload Images
      │
      ▼
Q1 → Person & Garment Understanding
      │
      ▼
Q2 → Human Parsing & Mask Generation
      │
      ▼
Q3 → CatVTON Virtual Try-On
      │
      ▼
Q4 → Automated Evaluation
      │
      ▼
Display Results
```

## Features

- Upload person image
- Upload garment image
- Automatic pipeline execution
- Processing time measurement
- Generated try-on preview
- Garment attribute visualization
- Garment Fidelity score
- Identity Preservation score
- VLM Judge score
- Evaluation explanation
- Rejects images without a person
- Warns users for side and seated poses
- Attempts to reject multiple-person images

---

# Models Used

| Task | Model |
|------|-------|
| Q1 | MiniCPM-V-2.6 |
| Q2 | CatVTON AutoMasker |
| Q2 | SCHP |
| Q2 | DensePose |
| Q2 | rembg |
| Q3 | CatVTON |
| Q4 | OpenCLIP |
| Q4 | MiniCPM-V-2.6 |

---

# Known Limitations

- Performance depends on image quality.
- Front-facing standing poses generally produce the best results.
- Heavy occlusions or uncommon poses may reduce generation quality.
- Very complex garment structures may introduce visual artifacts.
- Multiple-person detection relies on the Vision Language Model and may occasionally misclassify crowded scenes.

---

# Future Improvements

- Integrate a dedicated person detector for more reliable multi-person validation.
- Improve handling of complex poses and severe occlusions.
- Support higher-resolution image generation.
- Optimize model loading and inference speed.
- Extend support to additional garment categories.

---

# Dependencies

Major libraries used:

- PyTorch
- Transformers
- Diffusers
- OpenCLIP
- Hugging Face Hub
- Gradio
- Pillow
- OpenCV
- NumPy
- rembg

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

# Demo

The demonstration video showcases:

- End-to-end virtual try-on pipeline
- Garment and person understanding
- Human parsing and mask generation
- CatVTON inference
- Automated evaluation
- Gradio user interface
- Input validation
- Pose warnings
- Generated virtual try-on results

---

# References

- CatVTON
- MiniCPM-V-2.6
- OpenCLIP
- SCHP
- DensePose
- rembg
- Hugging Face
- Gradio

---

# Acknowledgements

This project was built using several excellent open-source projects.

Special thanks to:

- CatVTON
- MiniCPM-V Team
- Hugging Face
- OpenCLIP
- SCHP
- DensePose
- rembg
- Gradio