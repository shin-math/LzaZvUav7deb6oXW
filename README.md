# Page Flip Detection using CNN and Transfer Learning

## Project Overview

This project focuses on detecting whether a page is being flipped or not using deep learning and computer vision techniques. The dataset consists of image frames extracted from smartphone videos and labeled as:

- `flip`
- `notflip`

The objective was to build an image classification model capable of identifying page-flipping actions from single image frames.

Two deep learning approaches were implemented and compared:

1. Custom CNN 
2. MobileNetV2 using Transfer Learning

The final MobileNetV2 model achieved the best performance with an F1 Score of **0.9623**.

---

# Problem Statement

Predict whether a given image contains a page-flipping action.

---

# Dataset Description

The dataset contains extracted image frames from smartphone videos.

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

The dataset was relatively balanced across both classes.

---

# Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- PIL

---

# Project Workflow

## 1. Data Loading

The dataset ZIP file was uploaded to Google Colab and extracted using Python's `zipfile` module.

---

# 2. Exploratory Data Analysis (EDA)

EDA steps included:

- Checking class distribution
- Visualizing sample images
- Analyzing image dimensions

### Findings

- Average image dimensions:
  - Width: 1080
  - Height: 1920
- The dataset was balanced.
- Images represented different stages of page flipping.

---

# 3. Data Preprocessing

The following preprocessing techniques were applied:

- Image resizing to `224 × 224`
- Image normalization
- Data augmentation:
  - Rotation
  - Zoom
  - Horizontal flip

---

# 4. Models Implemented

## A) Custom CNN (Base Model)

A CNN model was built from scratch using:

- Conv2D
- MaxPooling
- Flatten
- Dense
- Dropout

### Base CNN Result

| Model | F1 Score |
|---|---|
| Base CNN | 0.9204 |

---

## B) MobileNetV2 Transfer Learning Model

MobileNetV2 pretrained on ImageNet was used as a feature extractor and later fine-tuned for better performance.

### Why MobileNetV2?

- Faster training
- Better feature extraction
- Lower computational cost
- Improved generalization

---

# Final Model Architecture

```plaintext
MobileNetV2
    ↓
GlobalAveragePooling2D
    ↓
Dense Layer
    ↓
Dropout
    ↓
Sigmoid Output Layer
```

---

# 5. Fine-Tuning

The final layers of MobileNetV2 were unfrozen and retrained on the dataset to improve performance.

---

# 6. Regularization Techniques

To reduce overfitting:

- Dropout layers were used
- EarlyStopping was implemented

---

# 7. Model Evaluation

The models were evaluated using:

- F1 Score
- Confusion Matrix
- ROC Curve
- Accuracy and Loss graphs

## Model Comparison

| Model | F1 Score |
|---|---|
| Base CNN | 0.9204 |
| MobileNetV2 | 0.9623 |

---

# Best Performing Model

## MobileNetV2 with Fine-Tuning

MobileNetV2 achieved the best performance with an F1 Score of **0.9623**, outperforming the baseline CNN model.

The transfer learning approach provided:

- Better feature extraction
- Faster convergence
- Better generalization
- Improved classification performance

---

# Visualizations

The following visualizations were generated:

- Class distribution graph
- Sample image visualization
- Accuracy vs Validation Accuracy
- Loss vs Validation Loss
- Confusion Matrix
- ROC Curve
- Prediction visualization

---

# Key Learnings

This project helped in understanding:

- Convolutional Neural Networks (CNNs)
- Transfer Learning
- Fine-Tuning
- Image Preprocessing
- Data Augmentation
- Model Evaluation Metrics

---

# Future Improvements

Possible future enhancements include:

- CNN + LSTM sequence modeling
- Real-time page flip detection
- Video-level classification
- TensorFlow Lite deployment

---

# Conclusion

This project successfully developed a page flip detection system using deep learning and transfer learning techniques.

The custom CNN model achieved an F1 Score of **0.9204**, while the MobileNetV2 transfer learning model achieved an improved F1 Score of **0.9623**.

The results demonstrate the effectiveness of transfer learning for computer vision classification tasks.
