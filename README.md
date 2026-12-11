# ☕ Latte Art Classification Using Deep Learning

A Computer Vision project that uses Deep Learning and Transfer Learning to classify coffee latte art into two categories: **Heart** and **Rosetta**.

The project implements a convolutional neural network based on **MobileNetV2**, pretrained on ImageNet and adapted to recognize latte art patterns through transfer learning and fine-tuning.

---

## 📌 Project Overview

Latte art is a technique of creating artistic patterns on the surface of espresso-based coffee drinks by pouring steamed milk into espresso.

The objective of this project is to develop an image classification system capable of automatically distinguishing between two common latte art designs:

- **Heart** – Heart-shaped latte art patterns.
- **Rosetta** – Leaf or fern-shaped latte art patterns.

The project explores image preprocessing, dataset analysis, transfer learning, model fine-tuning, and performance evaluation.

## 🎯 Objectives

- Build an image classification pipeline using TensorFlow and Keras.
- Analyze and visualize the image dataset.
- Apply image preprocessing and data augmentation.
- Implement transfer learning using MobileNetV2.
- Fine-tune the pretrained model to improve classification performance.
- Evaluate the model using accuracy, precision, recall, F1-score, and a confusion matrix.
- Develop a system capable of predicting latte art classes from individual images.

## 🧠 Model Architecture

The project uses **MobileNetV2**, a lightweight convolutional neural network originally pretrained on the ImageNet dataset.

Instead of training a deep neural network from scratch, pretrained feature extraction layers are reused and adapted to the latte art classification task.

### Architecture Pipeline

1. **Input Layer**
   - RGB images.
   - Input dimensions: 224 × 224 × 3.

2. **Data Augmentation**
   - Random horizontal flipping.
   - Random rotation.
   - Random zoom.

3. **Image Rescaling**
   - Pixel values are normalized to the range [-1, 1], as expected by MobileNetV2.

4. **MobileNetV2 Backbone**
   - ImageNet pretrained weights.
   - Used for extracting visual features.
   - Initially frozen during feature extraction.

5. **Global Average Pooling**
   - Converts extracted feature maps into a feature vector.

6. **Dropout**
   - Dropout rate: 0.3.
   - Helps reduce overfitting.

7. **Dense Output Layer**
   - One output neuron.
   - Sigmoid activation.
   - Binary classification.

### Training Strategy

The model was trained using two stages:

**Stage 1 – Feature Extraction**

The pretrained MobileNetV2 backbone was frozen while the classification head learned to distinguish between Heart and Rosetta patterns.

**Stage 2 – Fine-Tuning**

Selected pretrained layers were made trainable to adapt the feature representations to the target dataset.

The training process used:
- Adam optimizer.
- Binary cross-entropy loss.
- Early stopping.
- Learning rate reduction on plateau.
- Model checkpointing.

## 📊 Dataset

The dataset contains two classes:

| Class | Description |
|---|---|
| Heart | Heart-shaped latte art |
| Rosetta | Leaf-shaped latte art |

### Dataset Distribution

The final dataset audit reported the following distribution:

| Split | Heart | Rosetta | Total |
|---|---:|---:|---:|
| Training | 92 | 92 | 184 |
| Validation | 12 | 12 | 24 |
| Testing | 11 | 11 | 22 |
| **Total** | **115** | **115** | **230** |

The dataset is organized into separate training, validation, and testing directories.

## 📈 Experimental Results

The final fine-tuned model achieved the following test performance:

| Metric | Result |
|---|---:|
| Test Accuracy | **86.36%** |
| Test Loss | 0.3710 |
| Macro F1-score | 0.86 |
| Weighted F1-score | 0.86 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Heart | 0.79 | 1.00 | 0.88 |
| Rosetta | 1.00 | 0.73 | 0.84 |
| **Macro Average** | **0.89** | **0.86** | **0.86** |

### Confusion Matrix

The final model produced the following confusion matrix:

| Actual / Predicted | Heart | Rosetta |
|---|---:|---:|
| Heart | 11 | 0 |
| Rosetta | 3 | 8 |

The model correctly classified all 11 Heart images and 8 out of 11 Rosetta images.

### Results Interpretation

The model demonstrates promising classification performance, particularly in recognizing Heart patterns.

However, some Rosetta images are incorrectly classified as Heart. This suggests that distinguishing between certain visual characteristics of the two classes remains challenging.

The relatively small dataset also means that the reported test accuracy should be interpreted cautiously. Further evaluation on a larger and more diverse dataset would help assess generalization.

## 🛠️ Technologies Used

- **Python** – Main programming language.
- **TensorFlow / Keras** – Deep learning framework.
- **MobileNetV2** – Pretrained CNN architecture.
- **NumPy** – Numerical computations.
- **Pandas** – Dataset analysis.
- **Matplotlib** – Data visualization and training curves.
- **Scikit-learn** – Model evaluation and classification metrics.
- **Pillow (PIL)** – Image processing.

## 📁 Project Structure

```text
latte-art-cv/
│
├── contact_sheets/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model_v3.keras
│   ├── latte_art_model_v3.keras
│   ├── training_results_v3.png
│   └── other evaluation artifacts
│
├── src/
│
├── analyze_errors.py
├── app.py
├── check_weights.py
├── compare_duplicates.py
├── compare_models.py
├── create_contact_sheets.py
├── dataset_audit.csv
├── dataset_audit.py
├── dataset_visualization.png
├── error_analysis.py
├── evaluate_model.py
├── fine_tune.py
├── inspection_heart.jpg
├── inspection_rosetta.jpg
├── predict_image.py
├── prepare_dataset.py
├── preprocessed_dataset.png
├── requirements.txt
├── train_model.py
├── visual_dataset_check.py
├── visual_dataset_report.csv
├── visualize_dataset.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/lleevvoonn/latte-art-cv.git
cd latte-art-cv
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

The repository contains separate scripts for dataset preparation, training, evaluation, and prediction.

For example:

```bash
python prepare_dataset.py
```

Train the model:

```bash
python train_model.py
```

Fine-tune the model:

```bash
python fine_tune.py
```

Evaluate the trained model:

```bash
python evaluate_model.py
```

Predict an individual image:

```bash
python predict_image.py
```

The dataset and model paths should be configured according to the project structure.

## 🔬 Future Improvements

Several improvements could further enhance the project:

- Expand the dataset with more diverse latte art images.
- Apply more advanced data augmentation techniques.
- Experiment with alternative architectures such as EfficientNet and ResNet.
- Investigate class-specific classification errors.
- Optimize hyperparameters and learning rates.
- Evaluate the model using cross-validation.
- Improve generalization through additional training data.
- Develop a more complete interactive image classification interface.