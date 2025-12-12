```markdown
# 🧪 Breast Tumor Classification – Preprocessing + No Masks

This folder contains the third approach:  
**image preprocessing + full-image classification** using Xception.

We start from the same unmasked images as in the previous approach, but apply additional preprocessing to improve image quality before feeding them to the CNN.

---

## 🧠 Idea & Motivation

Medical images often suffer from:

- noise,
- uneven illumination,
- low contrast in critical areas.

**Hypothesis:**  
If we preprocess images ( gaussian denoise + homomorphic filtering), the CNN may learn more robust and discriminative features.

---

## 🔧 Preprocessing Pipeline

For each input image:

1. **Gaussian Blur**  
   - Reduces high-frequency noise.
2. **Homomorphic Filtering**  
   - Corrects non-uniform illumination.
   - Enhances contrast between tissue types.
3. **Z-Score Normalization**  
   - Normalizes intensity distribution to zero mean and unit variance.

These operations are implemented using `scikit-image` / NumPy and are applied **before** feeding images into the Xception backbone.

---

## 🗂️ Data Setup

Expected structure:

```bash
Preprocessing/
├── dataset1/
│   ├── benign/
│   ├── malignant/
│   └── normal/
├── preprocessing_without_masks.py
├── Confusion matrix.png
└── Accuracy_Loss .png 

🧱 Model Architecture

Core model: Xception (same as in the Without Masks approach)

Input: preprocessed 512×512×3 images

Xception base (ImageNet weights, include_top=False)

GlobalAveragePooling2D

Dropout

Dense(3, activation="softmax")

Training strategy:

Similar two-stage training (frozen base → fine-tune top layers).

Number of epochs comparable or slightly higher than in the Without Masks approach.

Regularization:

Data augmentation is still used, but combined with preprocessing.

Class weights handle class imbalance.

Learning rate scheduling and early stopping to combat overfitting.

📈 Results

Best experiment with preprocessing yielded:

Validation Accuracy: ~85%

Malignant Recall: ~82%

Confusion Matrix

Accuracy & Loss

Observations:

Validation accuracy is slightly lower than the Without Masks approach.

Training tends to overfit a bit more in later epochs (validation loss starts increasing).

Preprocessing did not provide the expected boost in performance.

⚠️ Interpretation

Why might preprocessing not help here?

The pretrained Xception model is already very good at learning its own features from raw images.

Our preprocessing might:

remove subtle texture cues relevant for classification, or

introduce artifacts the network is not used to (compared to ImageNet-style images).

With a relatively small dataset, aggressive preprocessing can reduce the “natural” variety the model can learn from.

This does not mean preprocessing is useless in general – only that, in this setup, the raw + augmented images performed better.

✅ What This Shows

Preprocessing pipelines must be carefully designed and validated – they can help, but can also hurt performance.

For some tasks, a well-tuned CNN on raw (but augmented) images is strong enough.

This experiment is valuable because it shows what not to overcomplicate when working with limited medical datasets.

🧩 Skills in This Part

Implementing custom preprocessing for medical images

Integrating preprocessing into a Keras/TensorFlow training pipeline

Experiment design: comparing raw vs preprocessed inputs with the same model

