# Driver Drowsiness Detection System

## Project Overview

The **Driver Drowsiness Detection System** is a real-time computer vision application that detects signs of driver fatigue by monitoring eye states through a webcam.

The system uses a **Convolutional Neural Network (CNN)** to classify eye images into two categories:

- **Open:** The driver's eye is open.
- **Closed:** The driver's eye is closed.

When the system detects that both eyes remain closed for a specified period (default: 1.5 seconds), it identifies a potential drowsiness event and triggers an audio alert to warn the driver.

The main goal is to demonstrate how deep learning and computer vision can contribute to road safety.

---

## 1. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Building and training the CNN |
| OpenCV | Webcam access and image processing |
| MediaPipe | Face detection and eye landmark extraction |
| NumPy | Numerical operations and image arrays |
| Scikit-learn | Dataset splitting and evaluation metrics |
| Matplotlib | Visualizing training results |
| pyttsx3 | Audio alerts |

---

## 2. System Architecture

The system consists of two main stages:

### Stage 1: Model Training

1. Download the MRL Eye Dataset.
2. Read eye images and extract their labels.
3. Preprocess images and resize them to 64 × 64 pixels.
4. Split the dataset into training, validation, and testing sets based on subjects.
5. Train a CNN to recognize open and closed eyes.
6. Evaluate the model using accuracy, precision, recall, F1-score, and AUC.
7. Save the trained model for real-time prediction.

### Stage 2: Real-Time Drowsiness Detection

1. Capture video frames from the webcam.
2. Detect facial landmarks using MediaPipe Face Mesh.
3. Extract the left and right eye regions.
4. Preprocess both eye images.
5. Pass the eye images to the trained CNN.
6. Predict whether each eye is open or closed.
7. Monitor how long the eyes remain closed.
8. Trigger a visual and audio warning when the duration exceeds the configured threshold.

---

## 3. Dataset

### MRL Eye Dataset

The project uses the **MRL Eye Dataset**, which contains eye images collected under different conditions.

The dataset provides examples of:
- Open and closed eyes.
- Different subjects.
- People wearing glasses and without glasses.
- Different eye appearances and recording conditions.

### Dataset Labels

The image filenames contain information about each image.

Example:

`s0001_00123_0_0_1_0_0_01.png`

The fifth field represents the eye state:

- `1` = Open eye
- `0` = Closed eye

The model uses these labels as the ground truth during training.

---

## 4. CNN Model

A Convolutional Neural Network (CNN) is a deep learning architecture designed to recognize patterns in images.

Unlike traditional machine learning algorithms, CNNs automatically learn important image features during training.

### Why CNN?

We selected CNN because:
- It is suitable for image classification.
- It automatically extracts visual features.
- It can recognize patterns such as eyelid shape and eye appearance.
- It reduces the need for manually designed image features.

### CNN Workflow

1. **Input Layer:** Receives a grayscale eye image of size 64 × 64.
2. **Convolutional Layers:** Extract visual features such as edges, shapes, and eye patterns.
3. **ReLU Activation:** Introduces non-linearity into the network.
4. **Pooling Layers:** Reduce spatial dimensions while preserving important features.
5. **Flatten Layer:** Converts extracted feature maps into a one-dimensional vector.
6. **Dense Layers:** Learn relationships between extracted features.
7. **Output Layer:** Predicts the probability of the eye being open or closed.

The final prediction is used by the real-time detection system.

---

## 5. Installation and Setup

### Requirements

- Python 3.9–3.11 (depending on TensorFlow compatibility).
- Webcam.
- Internet connection for downloading dependencies and the dataset.

### Step 1: Clone or Download the Project

Download the project files and open the project directory.

```bash
cd "path/to/Driver-Drowsiness-Detection"
```

### Step 2: Create a Virtual Environment

```bash
python -m venv Driver_drowsiness_env
```

Activate it on Windows PowerShell:

```powershell
.\Driver_drowsiness_env\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install tensorflow opencv-python scikit-learn matplotlib numpy mediapipe pyttsx3
```

If the project already includes a `requirements.txt`, you can install its dependencies using:

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

1. Open Kaggle.
2. Search for **MRL Eye Dataset**.
3. Download the dataset.
4. Extract the downloaded files.

Example dataset location:

```text
E:\kaggle_cache\datasets\imadeddinedjerarda\mrl-eye-dataset\versions\1
```

Make sure the dataset directory contains the eye images, including images stored in subfolders.

---

## 6. Training the CNN Model

### Quick Test

Before starting full training, run a smaller experiment to verify that the dataset and training script work correctly.

```bash
python train.py --data_dir "E:\kaggle_cache\datasets\imadeddinedjerarda\mrl-eye-dataset\versions\1" --max_images 5000 --epochs 3
```

### Full Training

After confirming that everything works, start the full training process:

```bash
python train.py --data_dir "E:\kaggle_cache\datasets\imadeddinedjerarda\mrl-eye-dataset\versions\1" --epochs 15
```

### Training Process

During training:
- The CNN learns from labeled eye images.
- Training loss measures prediction errors.
- Validation data helps monitor generalization.
- The model updates its weights to improve classification performance.

### Dataset Splitting

The dataset is divided into:

- **Training Set:** Used to train the CNN.
- **Validation Set:** Used to monitor performance during training.
- **Testing Set:** Used for final evaluation.

Importantly, the split is performed by subject rather than randomly by image. This helps prevent images of the same person from appearing in both training and testing sets.

It provides a more realistic evaluation of how the model performs on previously unseen subjects.

---

## 7. Model Evaluation

The project generates several evaluation visualizations.

| Metric | What It Measures |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | How many predicted closed/open cases are correct |
| Recall | How many actual cases are successfully detected |
| F1-Score | Balance between precision and recall |
| AUC | Ability to distinguish between the two classes |

### Generated Visualizations

- **Training Curves:** Show training and validation accuracy and loss.
- **Confusion Matrix:** Shows correct and incorrect classifications.
- **ROC Curve:** Evaluates classification performance at different thresholds.
- **Misclassified Images:** Displays examples where the CNN made incorrect predictions.

These visualizations help us understand the strengths and limitations of the model.

---

## 8. Running the Real-Time Demo

After successful training, the model is saved inside the `results` directory.

Run:
.\Driver_drowsiness_env\Scripts\Activate.ps1

```bash
python demo.py --model results/eye_state_cnn.keras
```

### How to Test

1. Make sure your webcam is connected.
2. Run the demo.
3. Look directly at the camera.
4. Keep your eyes open to observe the normal state.
5. Close your eyes for approximately 1.5 seconds.
6. The system should display a drowsiness warning and trigger an audio alert.
7. Press `q` to exit.

### Detection Parameters

The system supports configurable detection parameters:

- `--closed_secs`: Duration the eyes must remain closed before triggering an alert.
- `--threshold`: Classification probability threshold.
- `--camera`: Webcam device index.

Example:

```bash
python demo.py --model results/eye_state_cnn.keras --closed_secs 1.5 --threshold 0.5 --camera 0
```

Use the default values if your script does not support all these optional arguments.

---

## 9. Project Structure

```text
Driver-Drowsiness-Detection/
│
├── train.py
├── demo.py
├── README.md
│
├── results/
│   ├── eye_state_cnn.keras
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── misclassified.png
│
└── Driver_drowsiness_env/
```

---

## 10. Challenges and Limitations

### 1. Dataset and Webcam Differences

The MRL dataset contains near-infrared eye images, while ordinary webcams usually capture visible-light images.

This difference can affect the CNN's classification accuracy.

**Possible improvements:**
- Fine-tune the model using eye images captured from a normal webcam.
- Apply histogram equalization consistently during training and testing.
- Increase training data diversity.

### 2. Head Movement

Large head rotations can make eye detection more difficult.

**Possible improvements:**
- Use facial landmarks to locate eye regions.
- Improve eye-region alignment.
- Include more head poses in the training data.

### 3. Lighting Conditions

Poor lighting may affect eye detection and image quality.

**Possible improvements:**
- Test under different lighting conditions.
- Apply image enhancement techniques.
- Use more diverse training images.

### 4. False Alerts

The system may occasionally classify an eye incorrectly.

**Possible improvements:**
- Adjust the classification threshold.
- Tune the closed-eye duration.
- Evaluate the trade-off between false alarms and missed detections.

---

## 11. Future Improvements

Possible extensions include:

- Detecting yawning using mouth landmarks.
- Monitoring head position and movement.
- Calculating Eye Aspect Ratio (EAR).
- Combining multiple fatigue indicators.
- Improving performance under different lighting conditions.
- Testing with more diverse webcam datasets.
- Developing a dashboard to display driver monitoring statistics.

---

## 12. Additional Experiments

To improve the project and achieve extra evaluation marks, we can perform:

### Experiment 1: CNN vs. MLP

Compare the CNN with a basic Multi-Layer Perceptron (MLP) using flattened 64 × 64 eye images.

Compare their test accuracy and classification performance.

### Experiment 2: Data Augmentation

Train two models:
- Model A: Without data augmentation.
- Model B: With data augmentation.

Compare their performance on unseen subjects.

### Experiment 3: Webcam Generalization

Test the trained model on team members under different conditions:
- Wearing glasses.
- Different lighting.
- Different camera angles.

### Experiment 4: Threshold Optimization

Experiment with different classification thresholds and closed-eye durations.

Analyze how these changes affect false alarms and missed detections.

---

## 13. Conclusion

The Driver Drowsiness Detection System demonstrates how Convolutional Neural Networks and computer vision can be integrated into a real-time application.

By combining CNN-based eye classification, MediaPipe facial landmarks, webcam monitoring, and audio alerts, the system can identify prolonged eye closure and warn the driver.

This project provides practical experience in deep learning, image processing, model evaluation, and real-time computer vision applications.

