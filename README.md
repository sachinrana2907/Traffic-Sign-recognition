# Traffic Sign Recognition Using Deep Learning (CNN)

A BCA-level deep learning project that classifies traffic-sign images into 43 categories from the German Traffic Sign Recognition Benchmark (GTSRB).

## Features
- CNN built with PyTorch.
- Automatically downloads GTSRB when training starts.
- Trains and evaluates the model.
- Saves the trained model in `models/traffic_sign_cnn.pth`.
- Streamlit web app for image upload and prediction.
- Shows prediction confidence and the top five model predictions.

## Requirements
- Python 3.10 or 3.11 recommended.
- Internet connection for the first dataset download.
- A few GB of free disk space for the dataset and installed packages.
- CPU is supported; GPU can make training faster.

## Setup and run

Open a terminal in this project folder.

### 1. Create and activate a virtual environment

Windows:
```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install packages
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train.py
```
The first run downloads the GTSRB training and test data. Training may take a while. You can change training settings, for example:
```bash
python train.py --epochs 10 --batch-size 64
```
After training, the model is saved to `models/traffic_sign_cnn.pth`. The test accuracy is printed in the terminal; actual accuracy depends on training settings and environment.

### 4. Start the web application
```bash
streamlit run app.py
```
Open the local address shown in the terminal, then upload a clear image containing one traffic sign.

## Project structure
```text
Traffic_Sign_Recognition_Deep_Learning/
├── app.py
├── model.py
├── train.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── VIVA_QUESTIONS.md
├── PRESENTATION_OUTLINE.md
├── data/
└── models/
```

## How it works
1. **Dataset:** GTSRB contains labelled images of 43 traffic-sign classes.
2. **Preprocessing:** Images are resized to 32 × 32, converted to tensors, and normalized.
3. **CNN:** Convolution layers learn image features; pooling reduces dimensions; fully connected layers classify the image.
4. **Training:** The network learns from labelled examples using cross-entropy loss and the Adam optimizer.
5. **Evaluation:** The trained network is evaluated on the dataset's test split.
6. **Prediction:** The Streamlit app loads the saved model and predicts the uploaded image.

## Important limitations
- This is a classroom demonstration, not a certified driver-assistance or road-safety system.
- The model is trained on GTSRB, so images from other countries, unusual camera angles, poor lighting, or signs not represented in the dataset may be classified incorrectly.
- Confidence is the model's score, not a guarantee that a prediction is correct.
