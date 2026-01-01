# 🟦 Visual Anomaly Detection using Variational Autoencoders (VAE)

This project implements a **VAE-based visual anomaly detection system** using the **MVTec AD dataset (Hazelnut category)**.  
The model is trained **only on normal images** and detects defects by measuring **reconstruction error** during inference.

The system provides:
- Image-level anomaly scores  
- Pixel-level defect localization (heatmaps)  
- Statistical thresholding for anomaly decision  

---

## 📌 Project Overview

In many industrial inspection tasks, defect samples are rare or unavailable.  
This project addresses the problem using **unsupervised anomaly detection**:

1. Train a **Variational Autoencoder (VAE)** on normal images only.
2. Reconstruct input images during inference.
3. Compute reconstruction error:
   - Low error → Normal  
   - High error → Anomalous  
4. Localize defects using pixel-wise error heatmaps.
5. Classify images using a statistically derived threshold.

---

## 🧠 Why Variational Autoencoder (VAE)?

- Learns a smooth latent distribution instead of memorizing pixels  
- Generalizes well to unseen defects  
- Robust to noise and small variations  
- Widely used in industrial inspection and research  

---

## 📂 Folder Structure

```
ANOMALY DETECTION 2/
│
├── data/
│   └── hazelnut/
│       ├── train/
│       └── test/
│           ├── good/
│           └── crack/
│
├── saved_models/
│   ├── encoder.keras
│   └── decoder.keras
│
├── AnomalyDetection_VAE_MVTec_V2.ipynb
├── AnomalyDetection_Execution_MVTec_V2.ipynb
└── README.md
```

---

## 📓 Notebooks

### 1️⃣ AnomalyDetection_VAE_MVTec_V2.ipynb (Training)

- Builds a convolutional VAE architecture  
- Uses a custom Sampling layer (reparameterization trick)  
- Trains only on **normal hazelnut images**  
- Optimizes reconstruction loss + KL divergence  
- Saves trained encoder and decoder models  

**Outputs**
- `saved_models/encoder.keras`
- `saved_models/decoder.keras`

---

### 2️⃣ AnomalyDetection_Execution_MVTec_V2.ipynb (Inference & Evaluation)

- Loads trained encoder and decoder  
- Uses deterministic inference via latent mean (`z_mean`)  
- Computes reconstruction error heatmaps  
- Calculates image-level anomaly scores  
- Selects threshold using normal data only  
- Visualizes anomaly score distributions  

---

## 🔍 Anomaly Detection Method

### Reconstruction Error
\[
\text{Error} = |x - \hat{x}|
\]

- Normal images → low reconstruction error  
- Defective images → high reconstruction error  

### Image-level Anomaly Score
Mean of pixel-wise reconstruction error.

### Thresholding
Threshold is computed from normal samples only:

```python
threshold = mean(good_scores) + 3 * std(good_scores)
```

Images with scores above the threshold are classified as anomalous.

---

## 🖼️ Results

- Clear separation between normal and defective samples  
- Accurate localization of defects (cracks, holes, surface damage)  
- Stable reconstructions using `z_mean`  
- Consistent behavior across multiple defect types  

---

## 🛠️ Technologies Used

- Python  
- TensorFlow / Keras  
- NumPy  
- Matplotlib  
- MVTec AD Dataset  

---

## 📈 Future Improvements

- Binary defect mask generation  
- ROC / AUC evaluation  
- Support for additional MVTec categories  
- Latent space visualization  
- Deployment-ready inference pipeline  

---

## 🎯 Resume Summary

> Built a VAE-based visual anomaly detection system with image-level anomaly scoring and pixel-level defect localization using reconstruction error on industrial inspection data.

---

## ✅ Status

This project demonstrates:
- Strong understanding of unsupervised deep learning  
- Correct VAE training and inference practices  
- End-to-end anomaly detection pipeline  

**Portfolio-ready and interview-defensible.**
