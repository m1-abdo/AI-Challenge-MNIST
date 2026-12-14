<div align="center">

# AI Challenge
### Interactive Artificial Intelligence Laboratory

**From data to learning, and from learning to intelligent applications.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-0E7490?style=for-the-badge)](https://ai-challenge-mnist-fcnhuydwcd8ywwxurev67i.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io/)

[English](README.md) | [العربية](README_AR.md)

An educational, interactive showcase of computer vision and deep learning across handwriting recognition, industrial surface inspection, and brain MRI image classification.

</div>

---

## Overview

**AI Challenge** is an interactive laboratory that demonstrates how machine-learning models can be developed, evaluated, and integrated into practical applications.

The application brings together three independent computer-vision experiments. Each uses a different dataset and model, and allows visitors to submit an input, view the predicted class, and compare the model's scores across its supported classes.

The project demonstrates the main stages of an applied AI workflow:

**Problem definition → Data preparation → Model training → Evaluation → Application integration → Interactive inference**

The goal is not to present these prototypes as finished commercial products. It is to make the development process understandable and explore how similar techniques could be adapted to real problems in manufacturing, healthcare research, and digital services.

**[Launch the live application](https://ai-challenge-mnist-fcnhuydwcd8ywwxurev67i.streamlit.app/)**

---

## Experiments

### 1. Handwritten Digit Recognition

**Task:** Recognize a handwritten digit from 0 to 9.

- The visitor draws a digit on an interactive canvas.
- The drawing is converted into a grayscale image and preprocessed to match the model's expected input.
- A Convolutional Neural Network (CNN) predicts one of the ten digit classes.
- The application displays the predicted digit and the scores for all classes.

**Dataset:** [MNIST](https://keras.io/api/datasets/mnist/), containing 60,000 training images and 10,000 test images. Each image is a 28 × 28 grayscale image.

**Model:** CNN built with TensorFlow/Keras.

**Recorded test result:** **99.20% accuracy** on the 10,000-image MNIST test set, after five training epochs.

### 2. Industrial AI Inspector — Steel Surface Defect Classification

**Task:** Classify an uploaded steel-surface image into one of six defect categories.

The application converts the uploaded image to grayscale, resizes it to 128 × 128 pixels, and normalizes pixel values to the 0–1 range before inference.

| Code | Class | Description |
|---|---|---|
| CR | Crazing | Fine surface cracks |
| IN | Inclusion | Inclusions in the material |
| PA | Patches | Surface patches |
| PS | Pitted Surface | Pitted or porous-looking surface |
| RS | Rolled-in Scale | Rolled-in oxide scale |
| SC | Scratches | Surface scratches |

**Dataset:** NEU-CLS, containing 1,800 grayscale images: 300 images per class. The images are originally 200 × 200 pixels. The project split the data into 1,260 training images, 270 validation images, and 270 test images.

**Model:** A custom CNN classifier.

**Recorded test result:** **95.19% accuracy** (257 correct predictions out of 270 test images).

> **Important limitation:** The six-class dataset does not include a Normal or defect-free class. The model therefore always selects among the six known defect categories. It cannot determine whether a steel product is defect-free, locate a defect, or measure its dimensions. This is an experimental classifier, not a certified industrial inspection system.

Dataset reference: [NEU surface defect dataset paper](https://www.mdpi.com/1996-1944/13/20/4629).

### 3. Medical AI — Brain MRI Image Classification

**Task:** Classify a brain MRI image into one of the four labels represented in the selected dataset:

- **Glioma**
- **Meningioma**
- **No Tumor** — a dataset label, not a medical conclusion
- **Pituitary**

The application converts the uploaded image to grayscale, resizes it to 160 × 160 pixels, and converts it to RGB for the model.

**Model:** MobileNetV2 with ImageNet pretraining, Transfer Learning, and fine-tuning of the final backbone layers.

**Dataset:** The selected [Brain Tumor MRI dataset repository](https://huggingface.co/datasets/AIOmarRehan/Brain_Tumor_MRI_Dataset) provides a subset of **1,311 images**, rather than the full 7,023-image collection. The prepared split contains 917 training images, 197 validation images, and 197 test images.

**Recorded V2 test results:**

| Metric | Result |
|---|---:|
| Accuracy | **81.22%** |
| Macro Precision | 81.27% |
| Macro Recall | 80.29% |
| Macro F1-score | **79.40%** |
| Test images | 197 |

Per-class results show why accuracy alone is not sufficient:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Glioma | 85.00% | 75.56% | 80.00% |
| Meningioma | 77.42% | 52.17% | 62.34% |
| No Tumor | 93.44% | 93.44% | 93.44% |
| Pituitary | 69.23% | 100.00% | 81.82% |

> **Medical and dataset limitations:** This is an educational image-classification experiment, not a diagnostic tool. It must not be used to diagnose or rule out a tumor, guide treatment, or make health decisions. No Tumor means only that the image has that label in the dataset; it does not establish that a patient is healthy. The selected source does not provide patient identifiers, so the split is image-level rather than patient-level. Images from the same patient may therefore not be guaranteed to stay within one split. The V2 test set had already been used to evaluate V1, so the V2 result is not an untouched external validation.

---

## Model Results at a Glance

| Experiment | Model | Test set | Test accuracy | Additional metric |
|---|---|---:|---:|---:|
| Digit Recognition | CNN | 10,000 | **99.20%** | Test loss: 0.0248 |
| Steel Defects | Custom CNN | 270 | **95.19%** | 257 / 270 correct |
| Brain MRI V2 | MobileNetV2 Fine-Tuning | 197 | **81.22%** | Macro F1: 79.40% |

These figures come from the evaluation reports included in this repository. They describe performance on the specific test splits used during development; they do not guarantee performance on new images or in real-world environments. Results across the three tasks should not be compared as though they were measured on the same problem or dataset.

Detailed reports:

- [MNIST training and test metrics](reports/training_metrics.json)
- [NEU-CLS V2 evaluation report](reports/neu_training_metrics_v2.json)
- [Brain MRI V2 evaluation report](reports/brain_mri_metrics_v2.json)

---

## How the Application Works

1. **Input:** The visitor draws a digit or uploads an image.
2. **Preprocessing:** The application reads the image, converts its color mode, resizes it, and normalizes pixel values where required.
3. **Model loading:** The relevant trained model is loaded from the `models/` directory.
4. **Inference:** The preprocessed image is passed to the selected model.
5. **Classification:** The model returns a score for each class; the class with the highest score is displayed as the prediction.
6. **Visualization:** The application displays the predicted class, class-score comparison, and available evaluation metrics.

The application uses Streamlit's resource caching to avoid reloading models on every interaction.

**Note:** Model scores, including Softmax outputs, are not necessarily calibrated probabilities and should not be interpreted as certainty.

---

## Technology Stack

| Technology | Role |
|---|---|
| Python 3.13 | Main programming language used in the development environment |
| TensorFlow / Keras | Model development, training, loading, and inference |
| Convolutional Neural Networks (CNNs) | MNIST and steel-defect classification |
| MobileNetV2 | Transfer-learning backbone for the MRI experiment |
| Transfer Learning / Fine-Tuning | Adapting pretrained image features to the MRI dataset |
| NumPy | Numerical arrays and image tensors |
| Pandas | Tabular presentation of class scores |
| Pillow (PIL) | Image loading, conversion, and resizing |
| Streamlit | Interactive web application |
| streamlit-drawable-canvas | Handwriting input canvas |
| GitHub | Source-code and project-version management |
| Streamlit Community Cloud | Public application hosting |

---

## Repository Structure

```text
AI-Challenge-MNIST/
├── README.md
├── README_AR.md
├── app.py
├── requirements.txt
├── requirements-data.txt
├── train_model.py
├── train_model.bat
├── run_app.bat
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── preprocessing.py
├── models/
│   ├── mnist_cnn.keras
│   ├── neu_surface_defects_v2_deploy.keras
│   └── brain_mri_mobilenetv2_v2.keras
└── reports/
    ├── training_metrics.json
    ├── neu_training_metrics_v2.json
    └── brain_mri_metrics_v2.json
```

The trained model files and evaluation reports required by the application are included in the repository. The original image datasets and local preparation files are not included.

---

## Run Locally

### Requirements

- Python **3.13** is the version used in the current development environment.
- Git.
- Internet access for installing dependencies and, on the first MNIST training run, downloading the dataset.
- Enough disk space for the Python environment and model files.

### 1. Clone the repository

```powershell
git clone https://github.com/m1-abdo/AI-Challenge-MNIST.git
cd AI-Challenge-MNIST
```

### 2. Create and activate a virtual environment

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The execution-policy command applies only to the current PowerShell session.

### 3. Install application dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the application

```powershell
python -m streamlit run app.py
```

Streamlit will provide a local address, usually:

```text
http://localhost:8501
```

### Required model and report files

The application expects these files to be present:

```text
models/
├── mnist_cnn.keras
├── neu_surface_defects_v2_deploy.keras
└── brain_mri_mobilenetv2_v2.keras

reports/
├── training_metrics.json
├── neu_training_metrics_v2.json
└── brain_mri_metrics_v2.json
```

The repository already includes these trained models and reports. You do not need to retrain them just to run the application.

---

## Training and Data Preparation

### MNIST

The repository includes `train_model.py` for training the MNIST CNN. It downloads MNIST on the first run, caches the dataset locally, trains the model, evaluates it on the test set, and saves the model and metrics.

```powershell
python train_model.py --epochs 5
```

Outputs:

- `models/mnist_cnn.keras`
- `reports/training_metrics.json`
- `data/mnist.npz` — local dataset cache

### Industrial and Brain MRI models

The current repository includes the trained model files and their evaluation reports for these experiments. It does **not** include the complete training pipelines or original image datasets for the industrial and MRI models.

The optional `requirements-data.txt` file contains an additional dependency for local Brain MRI dataset preparation. It is not required to run the deployed Streamlit application:

```powershell
python -m pip install -r requirements-data.txt
```

Do not commit large raw datasets, private medical images, virtual environments, or temporary files to the public repository.

---

## Deployment

The live application is hosted on [Streamlit Community Cloud](https://share.streamlit.io/).

To deploy your own copy:

1. Push the application code, `requirements.txt`, trained model files, and required reports to GitHub.
2. Open Streamlit Community Cloud and connect your GitHub account.
3. Select this repository, the `main` branch, and `app.py` as the entry point.
4. Deploy the application and check the logs if dependency installation or model loading fails.

See the [official Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

---

## Limitations and Responsible Use

- This project is an educational and experimental prototype, not a certified industrial, medical, or commercial product.
- A high test score on a particular dataset does not guarantee performance on new data, different cameras, different image quality, or different operating environments.
- The steel-defect classifier has six defect classes and no defect-free class; it does not localize defects.
- The MRI classifier is not a diagnostic system and must not be used for medical decisions.
- The MRI source subset lacks patient identifiers, preventing a verified patient-level split.
- Model output scores are not necessarily calibrated probabilities.
- Images outside the training distribution may still be assigned to one of the model's known classes.
- Do not upload identifiable patient images, private data, or confidential industrial images to the public demo.

## Dataset References

- [MNIST — TensorFlow/Keras dataset documentation](https://keras.io/api/datasets/mnist/)
- [NEU-CLS — Steel surface defect dataset reference](https://www.mdpi.com/1996-1944/13/20/4629)
- [Brain Tumor MRI Dataset — Hugging Face](https://huggingface.co/datasets/AIOmarRehan/Brain_Tumor_MRI_Dataset)

Please review the original dataset terms and attribution requirements before redistributing data or using it commercially. The presence of a dataset reference in this project does not transfer ownership of the original data.

---

<div align="center">

**AI Challenge — From Data to Intelligent Applications.**

</div>
