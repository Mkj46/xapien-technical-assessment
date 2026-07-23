# Mini Virtual Try-On Assessment

**Candidate:** Madhavkrishna J
**Email:** madhav46krishna@gmail.com 
**GitHub:** (https://github.com/Mkj46/xapien-technical-assessment) 
**Demo Video:(https://drive.google.com/file/d/1lIrsw8CDEHHjRH5ewPZezAoMQOHVI3gT/view?usp=drive_link)

---

# Project Overview

This project implements an end-to-end virtual try-on pipeline consisting of five tasks:

- **Q1:** Garment & Person Attribute Extraction
- **Q2:** Human Parsing & Garment Segmentation
- **Q3:** Virtual Try-On Generation
- **Q4:** Automated Evaluation
- **Q5:** Interactive Gradio Web Application

The system accepts a person image and a garment image, generates a virtual try-on result, and evaluates the generated image using multiple quality metrics.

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

# Installation

Clone the repository.

```bash
git clone <repository-url>
cd xapien-assessment
```

Create a virtual environment.

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# Running the Application

Launch the Gradio interface.

```bash
python Q5/app.py
```

Open the displayed local URL in your browser.

---

# Q1 – Garment & Person Understanding

## Model

**MiniCPM-V-2.6**

### Why this model?

MiniCPM-V-2.6 is an open-source Vision Language Model capable of extracting structured information from images while remaining lightweight enough to run on a single GPU. It provides reliable garment attribute extraction and basic person understanding required for the assignment.

### Outputs

- Garment type
- Sleeve length
- Neckline
- Primary color
- Pattern
- Pose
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

### Tasks

- Human parsing
- Garment mask generation
- Agnostic image creation
- Garment background removal

### Licenses

- CatVTON – Research License
- rembg – MIT License

---

# Q3 – Virtual Try-On

## Model

CatVTON

### Pipeline

1. Person image preprocessing
2. Garment segmentation
3. Mask generation
4. CatVTON inference
5. Generated try-on image

---

# Q4 – Evaluation

Three evaluation metrics are computed.

### Garment Fidelity

CLIP similarity between the generated clothing and the input garment.

### Identity Preservation

CLIP similarity between the original person and generated person.

### VLM Judge

MiniCPM-V-2.6 evaluates:

- garment correctness
- fit
- realism

and returns

- score (0–10)
- reasoning

---

# Q5 – Gradio Application

The Gradio application integrates all previous tasks into a single interface.

Workflow:

```
Upload Person
        │
        ▼
       Q1
        │
        ▼
       Q2
        │
        ▼
       Q3
        │
        ▼
       Q4
        │
        ▼
 Display Result
```

The interface displays:

- Generated try-on image
- Garment attributes
- Garment Fidelity Score
- Identity Preservation Score
- VLM Judge Score
- Evaluation Reason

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
- Front-facing standing poses produce the best results.
- Complex poses and heavy occlusions may reduce try-on quality.
- Garments with thin straps or unusual shapes may produce artifacts.
- The current implementation does not explicitly reject non-person images before processing.

---

# Future Improvements

- Automatic non-person image detection.
- Better pose validation.
- Multi-person image rejection.
- Higher-resolution try-on generation.
- Faster inference through optimized model loading.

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
- rembg
- OpenCV
- NumPy

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

# Demo

The demonstration video shows:

- Successful virtual try-on
- End-to-end execution
- Generated result
- Evaluation metrics
- Gradio interface

---

# Acknowledgements

- CatVTON
- MiniCPM-V
- Hugging Face
- OpenCLIP
- Gradio