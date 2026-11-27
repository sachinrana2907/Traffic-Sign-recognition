# PROJECT REPORT
## Traffic Sign Recognition Using Deep Learning

### 1. Introduction
Traffic signs provide important information to road users. This project uses deep learning to identify traffic signs from images. A Convolutional Neural Network (CNN) learns visual patterns and classifies an uploaded image into one of 43 traffic-sign categories.

### 2. Problem Statement
Manual identification of traffic signs from images can be time-consuming. The aim is to build an educational image-classification system that predicts the category of a traffic sign automatically.

### 3. Objectives
- Understand deep learning and CNN.
- Work with a labelled image dataset.
- Preprocess traffic-sign images.
- Train and evaluate a CNN model.
- Build a simple web interface for image prediction.

### 4. Tools and Technologies
- Python
- PyTorch and Torchvision
- Streamlit
- Pillow
- GTSRB dataset

### 5. Dataset
The project uses the German Traffic Sign Recognition Benchmark (GTSRB). It contains images belonging to 43 traffic-sign classes. The training script downloads the dataset through Torchvision.

### 6. Methodology
First, the dataset is downloaded and loaded. Each image is resized to 32 × 32 pixels, converted into a tensor, and normalized. A CNN with convolution, batch normalization, ReLU, and max-pooling layers extracts image features. Fully connected layers classify the features into 43 classes. The model is trained with the Adam optimizer and cross-entropy loss. It is then evaluated on the test split and saved for use in the web application.

### 7. Modules
1. Dataset loading
2. Image preprocessing
3. CNN model construction
4. Model training
5. Model evaluation
6. Web-based prediction

### 8. Expected Output
The user uploads a traffic-sign image. The application displays the predicted sign category, model confidence, and top five predictions. The actual test accuracy is printed after training and should be recorded from the user's own run.

### 9. Applications
- Educational demonstrations of traffic-sign classification
- Image classification research
- Prototype computer-vision learning
- Understanding intelligent transportation concepts

### 10. Limitations
The model may make mistakes on blurry, rotated, poorly lit, or unfamiliar images. It is not intended to control a vehicle or replace a driver's attention to real road signs.

### 11. Conclusion
This project demonstrates how a CNN can learn visual features from labelled images and classify traffic signs. It provides practical experience in dataset handling, preprocessing, model training, evaluation, and deployment through a web application.

### 12. Future Scope
- Train with more diverse traffic-sign images.
- Add data augmentation.
- Improve model performance and test on additional datasets.
- Explore real-time video classification as a separate research extension.
