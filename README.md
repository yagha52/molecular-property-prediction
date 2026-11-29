# Molecular Property Prediction: Classical ML vs. GNNs vs. Chemical Transformers

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-Graph_Neural_Networks-3C2179.svg)](https://pyg.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-ChemBERTa-yellow.svg)](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR)
[![Streamlit](https://img.shields.io/badge/Streamlit-App_Ready-FF4B4B.svg)](https://streamlit.io/)

A comparative study investigating classical machine learning, graph representation learning, and pretrained chemical language transformers for **Blood-Brain Barrier Penetration (BBBP)** classification.

---

## Overview
Predicting whether small-molecule drug candidates cross the Blood-Brain Barrier (BBB) is a central challenge in pharmacology:
* **Central Nervous System (CNS) Candidates:** Must reliably permeate the barrier to engage therapeutic neural targets.
* **Peripheral Therapeutics:** Must be excluded to prevent neurotoxicity and cognitive adverse events.

This repository implements and benchmarks three modeling paradigms across topological, spatial graph, and sequential representations:
1. **Classical Machine Learning (Kernel Methods):** 1024-bit circular Morgan Fingerprints (ECFP4) with Support Vector Machines (RBF Kernel) and Random Forest.
2. **Deep Learning (Graph Neural Networks):** 3-layer Graph Convolutional Network (`GCNConv` via PyTorch Geometric) with batch normalization, dropout, and dual mean/max global pooling readout.
3. **Chemical Language Transformer:** Fine-tuned `ChemBERTa-77M-MTR` (RoBERTa pre-trained on 77M molecules via masked language modeling) on SMILES character sequences.

---

## Benchmark Results (MoleculeNet BBBP Test Set)

| Model Paradigm | Input Representation | Accuracy | Precision | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kernel SVM (RBF)** | 1024-bit Morgan Fingerprint | 94.6% | 0.952 | 0.965 | **0.968** |
| **Random Forest** | 1024-bit Morgan Fingerprint | 92.6% | 0.938 | 0.954 | **0.964** |
| **3-Layer GCN** | Molecular Graph (Atoms & Bonds) | 91.2% | 0.931 | 0.941 | **0.964** |
| **ChemBERTa (77M)** | Raw SMILES Character Tokens | 91.2% | 0.931 | 0.942 | **0.962** |

---

## Repository Structure
```
molecular_property_prediction/
├── app.py                             # Interactive Streamlit web application
├── train_local.py                     # Standalone offline training & evaluation script
├── molecular_property_prediction.ipynb # Interactive Jupyter/Colab notebook
├── BBBP.csv                           # MoleculeNet BBBP benchmark dataset
├── requirements.txt                   # Dependency specifications
└── README.md                          # Project documentation
```

---

## Quick Start

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/your-username/molecular-property-prediction.git
cd molecular-property-prediction
pip install -r requirements.txt
```

### 2. Run the Interactive Web Dashboard
Launch the Streamlit interface locally:
```bash
streamlit run app.py
```
The interface allows users to input arbitrary SMILES strings or select clinical pharmaceuticals, rendering 2D molecular structures and computing multi-model permeability probabilities.

### 3. Reproduce Training & Evaluation
To train all models and generate the evaluation figures from scratch:
```bash
python train_local.py
```
This produces:
* `comparative_roc_and_loss_curves.png`: Overlay of ROC curves and GCN training dynamics.
* `confusion_matrices.png`: Confusion matrices across all three paradigms.
* `best_gcn_model.pt`: Checkpoint of the highest-performing GCN weights.

---

## Dataset Reference
* Martins, I. F., et al. (2012). *A Bayesian approach to in silico blood-brain barrier penetration modeling.* Journal of Chemical Information and Modeling, 52(6), 1686-1697.
* MoleculeNet Benchmark: [Stanford MoleculeNet](https://moleculenet.org/)
