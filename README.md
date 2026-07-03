# SCAN: Statistical Characteristic Alignment and Cross-Attention for Multimodal Prostate Image Registration

This repository contains the official implementation of:

**SCAN (Statistical Characteristic Alignment and Cross-Attention)**  
A plug-and-play framework for multimodal prostate image registration.

---

## 📌 Overview

Multimodal prostate image registration (e.g., MRI-TRUS and T2WI-DWI) is challenging due to:

- Large cross-modal appearance discrepancies  
- Significant non-rigid anatomical deformation  
- Weak intensity-based similarity correspondence  

To address these issues, we propose **SCAN**, which improves registration performance by:

1. **Statistical Characteristic Alignment (SCA)**  
   Aligns intensity statistics between moving and fixed images to reduce cross-modal discrepancy.

2. **Cross-Attention Multi-scale Fusion (CAF)**  
   Injects generation features into the registration backbone to improve correspondence learning.

SCAN is a **plug-and-play module**, compatible with multiple registration backbones.

---

## 🚀 Key Features

- ✔ Plug-and-play design (no modification to backbone required)
- ✔ Compatible with CNN and Transformer-based registration models
- ✔ Improves multimodal correspondence learning
- ✔ Works on MRI-TRUS and MRI sequence registration tasks
- ✔ Consistent performance gains across multiple datasets

---

## 🧠 Method

SCAN consists of two main components:

- **Pseudo Image Generation Branch**  
  Produces a statistically aligned intermediate image.

- **Cross-Attention Fusion Module**  
  Enhances deformation estimation using multi-scale features.

---

## 📊 Supported Backbones

- VoxelMorph
- TransMorph
- TransMatch
- RDP
- ModeT-v2

---


## ⚙️ Requirements

```bash
Python >= 3.8
PyTorch >= 1.10
CUDA >= 11.3
numpy
scipy
SimpleITK
nibabel
