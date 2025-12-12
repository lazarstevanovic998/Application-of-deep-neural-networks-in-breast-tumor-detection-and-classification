## 🧾 `With_Masks/README.md`

```markdown
# 🎯 Breast Tumor Classification – With ROI Masks

This folder contains the first approach of the project:  
training a CNN on **X-ray images where the tumor region is explicitly masked (ROI)**.

By masking the background tissue, the model focuses almost entirely on the lesion itself.

---

## 🧠 Idea & Motivation

Radiologists often visually focus on the region of interest (ROI) where the tumor is located.  
Here we emulate that: instead of showing the full mammogram, we show only the masked tumor area.

**Goal:**  
Find out how well a relatively light model (**MobileNetV2**) can perform when the input is “clean” and focused only on the tumor region.

---

## 🗂️ Data Setup

Expected structure:

```bash
With_Masks/
├── dataset1 with masks/
│   ├── benign/
│   ├── malignant/
│   └── normal/
├── train_with_masks.py
├── Accuracy&loss.PNG
└── Confusion matrix.PNG
Each image in dataset1 with masks:

is a grayscale X-ray,

has surrounding tissue masked out,

belongs to one of 3 classes: benign, malignant, normal.

The dataset folder itself is to GitHub.


🧱 Model Architecture
Core model: MobileNetV2 (pretrained on ImageNet)

MobileNetV2(weights="imagenet", include_top=False)

Input: 300×300×3 (grayscale images stacked into 3 channels)

GlobalAveragePooling2D

Dropout (e.g. 0.2–0.3)

Dense(3, activation="softmax")

Training strategy:

Stage 1 – Freeze base:

Freeze all MobileNetV2 layers

Train only new classifier head

Stage 2 – Fine-tune top layers:

Unfreeze last several blocks of MobileNetV2

Reduce learning rate (e.g. 1e-5)

Continue training until validation accuracy stops improving

Regularization:

Dropout in the classifier

Class weights to compensate for malignant/normal imbalance

Early stopping or manual monitoring of validation metrics

📈 Results

Based on the best experiment:

Validation Accuracy: ~89%

Malignant Recall (Sensitivity): ~93%

Confusion matrix is strongly diagonal, especially for malignant class.

Confusion Matrix


Accuracy & Loss

Training/validation accuracy rises smoothly, and there is only a small gap between them, indicating good generalization without heavy overfitting.

✅ What This Shows

Even a lightweight CNN like MobileNetV2 can achieve very strong performance when the input is focused on the tumor region.

Explicit ROI masking is a powerful signal:
the network doesn’t need to search the entire mammogram for the lesion.

This setup is particularly useful if segmentation masks are already available in a clinical pipeline.

🧩 Skills in This Part

Transfer learning with MobileNetV2 for medical images

Working with masked ROI images

Fine-tuning on a small dataset using class weights and dropout

Interpreting confusion matrices for clinical relevance (malignant recall)