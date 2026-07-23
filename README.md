# Xapien Innovatus - Technical Assessment

**Candidate:** Madhavkrishna

## Overview

This repository contains my solutions for the Xapien Innovatus Software Engineering Intern Technical Assessment.

## Folder Structure

```
Q1/
Q2/
Q3/
```

---

# Q1 – Image Captioning

### Model
- MiniCPM-V-2.6

### Language
- Python

### Framework
- PyTorch + Transformers

### Run

```bash
cd Q1
python q1.py
```

### Output

```
Q1/outputs/
```

---

# Q2 – Garment Segmentation & Mask Generation

### Model
- CatVTON AutoMasker

### Language
- Python

### Description

This module preprocesses the input images by generating:

- Agnostic masks
- Human parsing maps
- Segmented garment images

These outputs are used as inputs for the virtual try-on pipeline in Q3.

### Run

```bash
cd Q2
python q2.py
```

### Output

```
Q2/outputs/
```

---

# Q3 – Virtual Try-On

### Model
- CatVTON

### Language
- Python

### Description

The agnostic masks generated in Q2 are reused to perform virtual try-on using the CatVTON model.

### Dataset Structure

```
Q3/dataset/vitonhd/
├── test/
│   ├── image/
│   ├── cloth/
│   └── agnostic-mask/
└── test_pairs_unpaired.txt
```

### Run

```bash
python CatVTON/inference.py \
    --dataset_name vitonhd \
    --data_root_path Q3/dataset/vitonhd \
    --output_dir Q3/outputs \
    --batch_size 5
```

### Output

```
Q3/outputs/vitonhd-512/unpaired/
```

### Note

The original CatVTON implementation assumed person images had a `.jpg` extension when locating agnostic masks. Since the provided dataset used `.png` images, the mask path generation was updated to correctly support `.png` files.

---

## Technologies Used

- Python
- PyTorch
- Transformers
- Diffusers
- Hugging Face
- CatVTON
- MiniCPM-V-2.6