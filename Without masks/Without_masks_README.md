
```markdown
# 🖼️ Breast Tumor Classification – Without ROI Masks

This folder implements the second approach:  
training a CNN directly on **full mammograms without any ROI masks**.

Here, the model must **both find and classify** the tumor within the entire image.

---

## 🧠 Idea & Motivation

In real clinical workflows, annotated masks are not always available.  
A robust system should be able to work with **raw images**.

**Goal:**  
Test whether a deeper and more expressive network (**Xception**) can approach or match the performance of the masked approach while using full images.

---

## 🗂️ Data Setup

Expected structure:

```bash
Without_Masks/
├── dataset1/
│   ├── benign/
│   ├── malignant/
│   └── normal/
├── without_masks.py
├── Accuracy&Loss.png
└── Confusion matrix.png
Images are unmasked grayscale X-rays.

Same 3 classes: benign, malignant, normal.

The network sees the entire breast anatomy, not just tumor regions.

🧱 Model Architecture

Core model: Xception (pretrained on ImageNet)

Xception(weights="imagenet", include_top=False)

Input: 512×512×3 (grayscale replicated to 3 channels)

GlobalAveragePooling2D

Dropout

Dense(3, activation="softmax")

Training strategy:

Stage 1: freeze Xception base, train new head.

Stage 2: unfreeze top layers for fine-tuning with a smaller learning rate.

Total training: e.g. 50 + 30 epochs with careful monitoring of validation metrics.

Regularization & Optimization:

Data augmentation (random flips, slight rotations, zoom)

Class weights for balancing malignant class

Dropout in classifier

Learning rate scheduling (e.g. cosine decay)

Early stopping (or manual stop when validation loss increases)

📈 Results

Best experiment achieved:

Validation Accuracy: 87%

Malignant Recall: ~93%

Performance very close to the ROI-masked approach, despite the more challenging input.

Confusion Matrix


Accuracy & Loss

Observations:

Training accuracy grows steadily.

Validation curves show good convergence with a moderate generalization gap.

Misclassifications mostly occur between visually similar classes (e.g. subtle benign vs. normal changes).

✅ What This Shows

A deeper architecture like Xception can learn to localize and classify tumors directly from full mammograms.

With sufficient augmentation and regularization, it is possible to keep malignant recall high even without explicit masks.

This approach is more realistic for deployments where segmentation masks are not available.

🧩 Skills in This Part

Fine-tuning a high-capacity CNN (Xception) on limited medical data

Designing augmentation to prevent overfitting on full images

Balancing model complexity with dataset size

Evaluating performance with a focus on malignant cases