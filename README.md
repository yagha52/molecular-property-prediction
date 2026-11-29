# Molecular Property Prediction: Classical ML vs. GNNs vs. Chemical Transformers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

An end-to-end comparative deep learning project for **Blood-Brain Barrier Penetration (BBBP)** classification, bridging classical kernel methods, graph representation learning, and modern chemical language transformers.

---

## 📌 Project Overview
The Blood-Brain Barrier (BBB) protects the central nervous system (CNS) by regulating the passage of molecules from the bloodstream into the brain. Predicting permeability computationally accelerates central nervous system drug design (e.g., neurotherapeutics) and flags non-CNS candidates with neurotoxic potential.

This project implements and rigorously compares **three distinct paradigms** of molecular modeling:
1. **Classical Machine Learning (Kernel Methods - Course Chapter 7):**
   - 1024-bit circular Morgan Fingerprints (ECFP4 equivalent)
   - Support Vector Machine with Radial Basis Function (RBF) kernel & Random Forest
2. **Deep Learning (Graph Convolutional Networks - Course Chapter 2):**
   - Molecules represented as 2D spatial graphs (nodes = atoms with elemental & hybridization features, edges = chemical bonds)
   - 3-Layer Graph Convolutional Network (`GCNConv` via PyTorch Geometric) with Batch Normalization, Dropout, and Global Pooling (Mean + Max pooling readout)
3. **State-of-the-Art Chemical Transformer:**
   - Raw SMILES character sequences
   - Fine-tuned **ChemBERTa** (`DeepChem/ChemBERTa-77M-MTR`), a RoBERTa-based architecture pre-trained on 77 million chemical molecules via masked language modeling

---

## 📁 Repository Structure
```
molecular_property_prediction/
├── molecular_property_prediction.ipynb   # Complete, self-contained Google Colab notebook
├── generate_notebook.py                  # Generator script for the notebook
├── requirements.txt                      # Python dependencies list
└── README.md                             # Project overview and instructions
```

---

## 🚀 How to Run in Google Colab (Fastest & Zero Setup)
1. Go to [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and select `molecular_property_prediction.ipynb` from this folder.
3. In Colab, navigate to **Runtime** > **Change runtime type** > Select **T4 GPU** (free tier).
4. Click **Runtime** > **Run all**.
   - *Setup takes ~20 seconds.*
   - *Total training & evaluation finishes in ~4 to 6 minutes.*

---

## 📊 Expected Outputs for the Project Report
Running the notebook automatically generates all artifacts required by `AI_Project_Report_Template.docx`:
* **Dataset Analysis:** Raw count, cleaned sample distribution (1: Permeable, 0: Non-Permeable), and 2D chemical structure grid image.
* **Comparative Benchmark Table:**
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - ROC-AUC
* **Saved Visual Figures (saved at 300 DPI):**
  - `comparative_roc_and_loss_curves.png`: Side-by-side ROC curve comparison across SVM, Random Forest, GCN, and ChemBERTa + GCN training loss and validation AUC curves.
  - `confusion_matrices.png`: Confusion matrices for all models.
* **Inference Demonstration:** Real-world testing on known clinical drugs (Aspirin, Caffeine, Ibuprofen, Dopamine, Diazepam).
