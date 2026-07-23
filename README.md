# Virtual Try-On Assessment - Submission

**Candidate name:** Madhav  
**Email:** madhav46krishna@gmail.com 
**Date:** 23 July 2026  
**GitHub repo link:** https://github.com/Mkj46/xapien-technical-assessment
**Demo video link (max 5 min):** Add your demo video link here  
**Colab notebook links (if used):** N/A

---

# Q1 - Garment & Body Understanding

### VLM chosen and why:
MiniCPM-V-2.6 was chosen as the Vision Language Model because it provides strong multimodal understanding while remaining lightweight enough to run efficiently on a single GPU. It extracts both garment attributes (type, sleeve length, neckline, color, pattern) and person attributes (pose, upper/lower body visibility) required for the virtual try-on pipeline.

### How to run:

```bash
python Q1/q1.py
```

or run the complete pipeline:

```bash
python Q5/app.py
```

### Known limitations:

- Performance depends on image quality.
- Occluded garments may reduce attribute extraction accuracy.
- Complex clothing patterns may occasionally be classified incorrectly.

---

# Q2 - Human Parsing & Segmentation

### Models used (parsing / background removal):

- CatVTON AutoMasker (DensePose + SCHP)
- rembg for garment background removal

### How to run:

```bash
python Q2/q2.py
```

### Edge cases handled / failed:

Handled:
- Different clothing colors
- Various poses
- Different upper garment styles

Limitations:
- Heavy occlusions
- Complex backgrounds
- Loose accessories covering clothing

---

# Q3 - End-to-End Try-On

### Try-on model chosen and why:

CatVTON was selected because it provides high-quality virtual try-on while preserving the person's identity and garment details. It integrates well with the generated masks and supports high-resolution image generation.

### Hardware used (GPU, VRAM):

- NVIDIA RTX 4000 SFF Ada
- 20 GB VRAM
- CUDA
- Ubuntu 22.04

### Constraints hit and workarounds:

- Faced GPU out-of-memory errors due to multiple large models loading simultaneously.
- Implemented lazy loading for MiniCPM and AutoMasker.
- Reused the same MiniCPM model for both Q1 and Q4.
- Moved MiniCPM back to CPU after inference to free GPU memory.
- Executed OpenCLIP on CPU to reduce GPU memory usage.

### How to run:

```bash
python Q3/q3.py
```

or

```bash
python Q5/app.py
```

---

# Q4 - Automated Quality Evaluation

### Metrics implemented:

- Garment Fidelity using OpenCLIP cosine similarity
- Identity Preservation using Structural Similarity Index (SSIM)
- Vision Language Model Judge using MiniCPM-V-2.6

### VLM-as-judge rubric prompt:

```text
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
```

### Results:

Evaluation results are stored in:

```
Q4/evaluation_template_q4.csv
```

---

# Q5 - Web Demo

### Framework:

Gradio

### How to launch:

```bash
python Q5/app.py
```

### Guardrails implemented:

- Validates that both person and garment images are uploaded.
- Checks whether CatVTON successfully generated an output image.
- Displays meaningful error messages for invalid inputs.
- Provides progress updates for every stage of the pipeline.

---

# Honest failure log

During development, several integration challenges were encountered:

- Initial Gradio dependency compatibility issues.
- Hugging Face authentication errors while downloading MiniCPM.
- Python import path issues across different modules.
- RGBA image compatibility issues during CatVTON inference.
- GPU out-of-memory errors caused by loading multiple large models simultaneously.
- Initially loaded separate MiniCPM models in Q1 and Q4, increasing GPU memory usage.
- OpenCLIP initially occupied GPU memory unnecessarily.

Solutions implemented:

- Updated package versions for Gradio compatibility.
- Fixed Hugging Face authentication.
- Corrected project import paths.
- Converted images to RGB before inference.
- Implemented lazy loading for large models.
- Reused a single MiniCPM model instance between Q1 and Q4.
- Moved OpenCLIP execution to CPU.
- Released GPU memory after inference by moving MiniCPM back to CPU.
- Added progress logging to simplify debugging and improve user feedback during inference.

---

## Project Structure

```
Q1/
├── q1.py

Q2/
├── q2.py

Q3/
├── q3.py

Q4/
├── q4.py
├── evaluation_template_q4.csv

Q5/
├── app.py
├── utils.py
```

---

## Running the Complete Pipeline

1. Activate the virtual environment.

```bash
source venv/bin/activate
```

2. Launch the web application.

```bash
python Q5/app.py
```

3. Upload:
- A person image
- A garment image

4. Click **Run Try-On**.

The application performs:

- Q1: Attribute Extraction
- Q2: Human Parsing & Garment Segmentation
- Q3: Virtual Try-On Generation
- Q4: Automatic Quality Evaluation

The final interface displays:

- Generated try-on image
- Extracted garment attributes
- Garment fidelity score
- Identity preservation score
- VLM evaluation score
- Reason generated by the VLM