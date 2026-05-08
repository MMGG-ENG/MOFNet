# MOFNet: Multimodal Olfactory Fusion Network for Neural Response Prediction

Official implementation of **MOFNet**, a multimodal deep learning framework for predicting olfactory fMRI responses from molecular structure, perceptual behavior, and breathing dynamics.

---

# Overview

MOFNet is designed to model the cross-level transformation:

```text
Molecular Structure → Perceptual Representation → Brain Response
```

The framework integrates:

* **1D molecular representations** (SMILES sequence)
* **2D molecular graphs**
* **3D molecular geometry**
* **Behavioral perceptual ratings**
* **Breathing dynamics / sniff parameters**

through a hierarchical multimodal fusion strategy for olfactory neural response prediction.

---

# Framework

The proposed MOFNet contains two-stage multimodal fusion:

## Stage 1: Molecular Cross-View Fusion

Three molecular representations are encoded independently:

* SMILES Encoder (1D)
* Graph Encoder (2D)
* Point Cloud Encoder (3D)

Cross-attention is then applied to obtain a unified molecular representation.

---

## Stage 2: Invertible Cross-Attention Fusion

The molecular embedding is further fused with:

* Behavioral perceptual features
* Breathing physiological signals

using an invertible cross-attention mechanism to model cross-modal interactions and hierarchical integration.

---

# Project Structure

```text
MOFNet/
│
├── config/                 # Training and experiment configuration files
├── Data/                   # Dataset and preprocessing outputs
├── model/                  # Model architectures
├── utils/                  # Utility functions
│
├── data_loader.py          # Dataset loading and preprocessing
├── main.py                 # Single training/testing entry
├── multi_main.py           # Multi-experiment or multi-seed training
│
└── README.md
```

---

# Dataset

This project is based on the **NEMO (Neural Encoding Models of Olfaction)** dataset.

The dataset includes:

* fMRI responses from human olfactory cortex
* 160 monomolecular odorants
* Behavioral perceptual ratings
* Breathing/sniff measurements

Target regions include:

* Orbitofrontal Cortex (OFC)
* Anterior Piriform Cortex (APC)
* Posterior Piriform Cortex (PPC)
* Amygdala

---

# Requirements

Recommended environment:

```bash
Python >= 3.9
PyTorch >= 2.0
PyTorch Geometric
NumPy
SciPy
scikit-learn
pandas
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Training

## Single Experiment

```bash
python main.py
```

---

## Multi-Seed / Multi-Experiment Training

```bash
python multi_main.py
```

---

# Model Inputs

## Molecular Features

* 1D SMILES sequence
* 2D molecular graph
* 3D molecular point cloud

## Behavioral Features

* 18-dimensional perceptual ratings

  * intensity
  * pleasantness
  * semantic odor descriptors
  * etc.

## Physiological Features

* Breathing/sniff parameters
* Inspiratory/expiratory dynamics
* Airflow statistics

---

# Key Features

* Multimodal neural response prediction
* Hierarchical olfactory representation learning
* Cross-attention molecular fusion
* Invertible cross-attention multimodal interaction
* Structure–perception–brain modeling
* ROI-level fMRI prediction

---

# Main Scientific Questions

This work investigates three key questions:

1. Whether multimodal integration provides complementary information beyond single-modality models for neural response prediction.

2. Whether prediction error reflects perceptual dimensions such as odor intensity and pleasantness.

3. Whether prediction performance follows the hierarchical organization of the olfactory system from primary to higher-order regions.

---
