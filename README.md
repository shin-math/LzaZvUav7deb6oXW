# Page Flip Detection using CNN and Transfer Learning

## Project Overview

This project focuses on detecting whether a page is being flipped or not using deep learning and computer vision techniques. The dataset consists of extracted image frames from smartphone videos labeled as:

- `flip`
- `notflip`

The goal is to build a robust image classification model capable of identifying page-flipping actions from single image frames.

Two approaches were implemented and compared:

1. Custom Base CNN
2. Transfer Learning using MobileNetV2

The final optimized MobileNetV2 model achieved an F1 Score of **0.95+**, demonstrating strong classification performance and generalization.

---

# Problem Statement

Predict whether a given image frame contains a page-flipping action.

---

# Dataset Description

The dataset contains extracted image frames from videos captured using smartphones.

## Dataset Structure

```plaintext
dataset/
│
├── training/
│   ├── flip/
│   └── notflip/
│
└── testing/
    ├── flip/
    └── notflip/
```

## Dataset Statistics

| Dataset | Flip | NotFlip |
|---|---|---|
| Training | 1162 | 1230 |
| Testing | 290 | 307 |

The dataset is relatively balanced, which helps produce reliable evaluation metrics.

---

# Technologies Used

## Programming Language

- Python

## Libraries

- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- PIL (Python Imaging Library)

## Deep Learning Models

- Custom CNN
- MobileNetV2 (Transfer Learning)

---

# Project Workflow

## 1. Data Loading

The dataset ZIP file was uploaded to Google Colab and extracted using Python's `zipfile` module.

```python
from google.colab import files
uploaded = files.upload()
```

```python
import zipfile

zip_path = "/content/images (1).zip"
extract_path = "/content/dataset"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Dataset extracted successfully")
```

---

# 2. Exploratory Data Analysis (EDA)

Several exploratory analysis steps were performed:

- Class distribution analysis
- Sample image visualization
- Image dimension analysis
- Pixel intensity inspection

## Findings

- The dataset was balanced across both classes.
- Average image dimensions:
  - Width: 1080
  - Height: 1920
- Images represented different stages of page flipping.

---

# 3. Data Preprocessing

The following preprocessing techniques were applied:

## Image Resizing

All images were resized to:

```python
224 × 224
```

## MobileNetV2 Preprocessing

```python
preprocess_input
```

This normalized images according to MobileNetV2 requirements.

## Data Augmentation

The following augmentations were applied:

- Rotation
- Zooming
- Horizontal flipping

```python
ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)
```

---

# 4. Base CNN Model

A custom Convolutional Neural Network was first implemented as a baseline model.

## Architecture

- Conv2D
- MaxPooling
- Conv2D
- MaxPooling
- Conv2D
- MaxPooling
- Flatten
- Dense Layer
- Dropout
- Output Layer

## Base CNN Performance

| Metric | Result |
|---|---|
| Validation Accuracy | 94.3% |

The base CNN produced strong results but required significantly more trainable parameters.

---

# 5. Transfer Learning using MobileNetV2

To improve performance and reduce computational complexity, transfer learning was implemented using MobileNetV2 pretrained on ImageNet.

## Why MobileNetV2?

MobileNetV2 was selected because:

- Lightweight architecture
- Faster training
- Efficient feature extraction
- Strong performance on image classification tasks
- Lower computational cost

---

# 6. Final Model Architecture

```plaintext
MobileNetV2
    ↓
GlobalAveragePooling2D
    ↓
Dense Layer (128 neurons)
    ↓
Dropout
    ↓
Sigmoid Output Layer
```

Initially, pretrained layers were frozen to use MobileNetV2 as a feature extractor.

Later, fine-tuning was applied by unfreezing the final layers of the network.

---

# 7. Fine-Tuning

Fine-tuning improved performance by allowing the model to adapt pretrained ImageNet features to the page-flipping dataset.

```python
base_model.trainable = True
```

Most layers remained frozen while only the last 30 layers were retrained.

---

# 8. Regularization Techniques

To reduce overfitting and improve generalization:

## Dropout

Used to prevent over-reliance on neurons.

## EarlyStopping

Training stopped automatically when validation loss stopped improving.

```python
EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)
```

---

# 9. Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve

## Final Results

| Metric | Score |
|---|---|
| Accuracy | 95% |
| F1 Score | 0.954 |
| Precision | 0.95 |
| Recall | 0.95 |

## Classification Report

```plaintext
precision    recall  f1-score

Flip       0.98      0.92      0.95
NotFlip    0.93      0.98      0.95
```

---

# 10. Visualizations

The following visualizations were generated:

- Class distribution graphs
- Sample images
- Accuracy vs Validation Accuracy
- Loss vs Validation Loss
- Confusion Matrix
- ROC Curve
- Prediction visualizations

These plots helped verify that the model generalized well and did not significantly overfit.

---

# Best Performing Model

## MobileNetV2 with Fine-Tuning

This was the best-performing model because:

- Lower computational cost
- Fewer trainable parameters
- Faster convergence
- Better feature extraction
- Higher F1 score
- Better generalization compared to the custom CNN

---

# Key Learnings

Through this project, the following concepts were explored:

- Convolutional Neural Networks (CNNs)
- Transfer Learning
- Fine-Tuning
- Image Preprocessing
- Data Augmentation
- Overfitting Prevention
- Model Evaluation Metrics
- Computer Vision Classification

---

# Future Improvements

Possible future enhancements include:

- Sequence-based modeling using CNN + LSTM
- 3D CNN architectures
- Video-level classification
- Real-time page flip detection
- Deployment using TensorFlow Lite

---

# Conclusion

This project successfully developed a deep learning-based page flip detection system using CNNs and transfer learning techniques.

The final MobileNetV2 fine-tuned model achieved strong classification performance with an F1 score above 0.95, demonstrating the effectiveness of transfer learning for computer vision tasks.
