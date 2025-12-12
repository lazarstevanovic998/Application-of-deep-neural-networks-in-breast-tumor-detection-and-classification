# 🧬 Breast Tumor Classification Using Deep Learning

This repository contains the practical part of my Master’s thesis:  
**“Application of Deep Neural Networks in Detection and Classification of Breast Tumor.”**

The goal is to automatically classify breast X-ray images into **benign, malignant, or normal** using **convolutional neural networks (CNNs)** and **transfer learning**.

I implement and compare **three different approaches**:

1. **With ROI Masks** – the tumor area is explicitly highlighted with masks  
2. **Without Masks** – the network sees the entire mammogram  
3. **Preprocessing + No Masks** – full images with additional preprocessing (gaussian denoising + homomorphic filtering)

Each approach has its own folder, code, results, and a dedicated README.

---

## 📌 What’s Inside

- ✅ Three training pipelines for breast tumor classification
- ✅ Transfer learning with **MobileNetV2** and **Xception**
- ✅ Training in two stages (frozen base + fine-tuning)
- ✅ Handling class imbalance with class weights
- ✅ Confusion matrices + accuracy/loss curves for all three approaches
- ✅ Discussion of what worked and what didn’t

---

## 📊 Approaches at a Glance

| Approach                     | Model        | Val Accuracy (≈) | Malignant  Recall  (≈)                    | Notes        |
|------------------------------|--------------|------------------|----------------------         |--------------|
| **With ROI Masks**           | MobileNetV2  | ~89%             | ~93%                           |Best overall performance;ROI help|
| **Without Masks**            | Xception     | 87%              | ~93%                           | Full-image classification       |
| **Preprocessing + No Masks** | Xception     | ~85%             | ~90%                           | Preprocessing did not improve results  |

> 🔍 The most important metric in a medical setting is **recall for malignant cases** – all three approaches are tuned to keep this high.

---

## 🧠 Problem & Dataset

The task:  
Given an X-ray image of the breast (mammogram), predict whether it belongs to:

- `benign` – non dangerous tumor
- `malignant` – dangerous tumor
- `normal` – no visible tumor

The images are grayscale clinical images organized in folders:

```bash
dataset1/
    benign/
    malignant/
    normal/

For the With Masks approach, a separate version is used:

dataset1_with_masks/
    benign/
    malignant/
    normal/


Here, the non-tumor region is masked out, so the CNN focuses on the lesion area.

⚠️ The original dataset is included in the GitHub repo (size/privacy).
To reproduce, use a 3-class breast tumor X-ray dataset organized in the same folder structure, or adapt the paths in the scripts.

🏗️ Project Structure
.
├── README.md                 # Project overview (this file)
├── With_Masks/
│   ├── README.md             # Approach 1: ROI masks + MobileNetV2
│   ├── with_masks.py         # (example name) training script
│   ├── dataset1 with masks/  # images with masks
│   ├── Accuracy&loss.PNG     # metrics plot
│   └── Confusion matrix.PNG  # confusion matrix
├── Without_Masks/
│   ├── README.md             # Approach 2: full images + Xception
│   ├── without_masks.py
│   ├── dataset1/             # unmasked images
│   ├── Accuracy&Loss.png
│   └── Confusion matrix.png
├── Preprocessing/
│   ├── README.md             # Approach 3: preprocessing + Xception
│   ├── preprocessing_without_masks.py
│   ├── dataset1/             # same images, preprocessed in code
│   ├── Confusion matrix.png # confusion matrix
│   └── Accuracy&loss.png    # accuracy/loss curve
└── ...


You can adjust filenames to match your actual script names.

⚙️ Tech Stack

Language: Python 3

Deep Learning: TensorFlow 2.x, Keras

Models: MobileNetV2, Xception (transfer learning from ImageNet)

Data Processing: NumPy, scikit-image (Gaussian blur, homomorphic filtering, Z-score normalization)

Metrics & Visualization: scikit-learn (confusion matrix), Matplotlib

🚀 Getting Started
1. Clone & open in VS Code
git clone <my-repo-url>.git
cd <my-repo-folder>
code .

2. Install dependencies
pip install tensorflow numpy matplotlib scikit-learn scikit-image

3. Prepare the dataset

Place images in the expected folders:

For With_Masks: With_Masks/dataset1 with masks/...

For Without_Masks: Without_Masks/dataset1/...

For Preprocessing: Preprocessing/dataset1/...

You can also customize paths inside each training script.

4. Run one of the approaches

Example: With masks

cd With_Masks
python train_with_masks.py


Example: Without masks

cd Without_Masks
python train_without_masks.py


Each script will:

load and split the dataset (train/validation),

build and compile the model,

train in 2 stages (frozen base + fine-tuning),

print metrics and save plots (confusion matrix + training curves).

📈 What I Focused On

Comparing three different input strategies on the same medical problem

Applying transfer learning and fine-tuning on very limited data

Handling class imbalance with class_weight

Using preprocessing (Gaussian blur, homomorphic filtering) and analyzing when it helps vs when it hurts

Evaluating models beyond accuracy (e.g., malignant recall)

🧩 Skills Demonstrated

Practical deep learning for medical imaging

TensorFlow/Keras model building & training

Model regularization (dropout, early stopping, learning-rate schedules)

Data preprocessing and augmentation for X-ray images

Interpreting confusion matrices and training curves

Clear structuring and documentation of experiments