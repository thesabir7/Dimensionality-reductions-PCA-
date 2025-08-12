# Day 8: Dimensionality Reduction with PCA

## 📌 Overview
This project demonstrates **Principal Component Analysis (PCA)** on the **Digits dataset**.  
We visualize high-dimensional (64D) digit images in **2D** and train a classifier on reduced data.

---

## 🔹 What is PCA?
**Principal Component Analysis** is a linear dimensionality reduction technique that:
- Projects data into a new coordinate system
- Preserves as much variance as possible
- Helps in visualization and speeding up models

**Benefits:**
- Reduces computation time
- Can remove noise
- Helps visualize high-dimensional data

---

## 📊 Dataset
- **Source:** `sklearn.datasets.load_digits()`
- **Shape:** 1797 samples × 64 features (8×8 pixel images)
