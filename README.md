<div align="center">

# 🫁 COVID-19 Detection from Chest X-Ray Images

<p align="center">
  <em>An automated deep learning framework for classifying COVID-19, Viral Pneumonia, and Normal chest radiographs.</em>
</p>

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch / TensorFlow](https://img.shields.io/badge/Deep%20Learning-CNNs-orange?style=flat)](https://github.com/PrathmeshWaghmare/Covid-19-Detection)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Report Issue](https://github.com/PrathmeshWaghmare/Covid-19-Detection/issues) • [Request Feature](https://github.com/PrathmeshWaghmare/Covid-19-Detection/issues)

---

</div>

## 📌 Overview

This project implements a Convolutional Neural Network (CNN) pipeline designed to identify and classify **COVID-19** positive cases from chest radiograph (X-ray) scans. 

By analyzing structural patterns and opacities in pulmonary scans, the model distinguishes between:
* **COVID-19 Positive**
* **Normal / Healthy Lungs**
* **Viral Pneumonia**

---

## 📊 Results & Performance

Below is the model evaluation and detection output on sample test radiographs:

<!-- Keeps your existing result image exactly as it is in your repository -->
<div align="center">
  <img src="result.png" alt="COVID-19 Detection Results" width="800px" />
</div>

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.8+
* **Deep Learning Framework:** PyTorch / TensorFlow / Keras
* **Computer Vision:** OpenCV, Pillow (PIL)
* **Data Processing & Visualization:** NumPy, Pandas, Matplotlib, Seaborn
* **Metrics:** Scikit-learn (Confusion Matrix, Precision, Recall, F1-Score)

---

## ✨ Key Features

* **Pre-processing & Augmentation:** Standardizes radiograph dimensions, contrast normalization, and data augmentations (flips, rotations, scaling) to avoid overfitting.
* **Feature Extraction:** Leverages deep CNN architectures for high-sensitivity feature extraction from chest scans.
* **Evaluation Metrics:** Evaluated using categorical cross-entropy loss, accuracy curves, confusion matrix, and ROC-AUC.

---

## 📂 Project Structure

```bash
Covid-19-Detection/
├── dataset/             # Train, validation, and test splits (or dataset links)
├── models/              # Saved model weights (.h5 / .pth)
├── notebooks/           # Training and inference Jupyter notebooks
├── src/
│   ├── dataset.py       # Data loading and augmentation pipelines
│   ├── model.py         # CNN model architecture definition
│   ├── train.py         # Training and validation loop
│   └── evaluate.py      # Metric computation and evaluation
├── result.png           # Visual evaluation and classification results
├── requirements.txt     # Python environment dependencies
└── README.md            # Project documentation
