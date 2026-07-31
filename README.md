# LLM-Driven Explainable Federated Learning for Plant Health Monitoring

## Overview

The **LLM-Driven Explainable Federated Learning for Plant Health Monitoring** project is an AI-powered decision support system designed to detect plant diseases from leaf images while providing interpretable predictions, privacy-preserving collaborative learning, causal analysis, and intelligent treatment recommendations.

The project integrates multiple Artificial Intelligence techniques into a unified framework, including:

- Deep Learning using MobileNetV2
- Explainable AI (Grad-CAM)
- Federated Learning using Flower (FedAvg)
- Causal Inference using EconML
- Hyperparameter Optimization using Optuna
- Large Language Model integration using Google Gemini
- Interactive deployment using Gradio

Unlike conventional plant disease classification systems that only predict disease labels, this framework also explains the prediction, estimates the causal impact of nitrogen levels on disease occurrence, trains collaboratively without sharing raw datasets, and generates context-aware treatment recommendations through a Large Language Model.

The system has been developed using the PlantVillage dataset containing 38 plant disease classes across 14 different crop species and demonstrates high classification performance together with explainability and privacy-preserving learning.

---

# Project Objectives

The primary objectives of this project are:

- Detect plant diseases using Deep Learning.
- Provide visual explanations of predictions using Explainable AI.
- Preserve data privacy through Federated Learning.
- Analyze the causal effect of nitrogen levels using EconML.
- Generate intelligent disease management recommendations using Google Gemini.
- Deploy an end-to-end web application using Gradio.

---

# Key Features

- Plant disease classification using MobileNetV2 Transfer Learning.
- Support for 38 plant disease classes.
- Grad-CAM based visual explanation of predictions.
- Federated Learning implementation using the Flower framework.
- FedAvg aggregation for privacy-preserving distributed model training.
- Hyperparameter optimization using Optuna.
- Causal inference using Double Machine Learning (DML) from EconML.
- Context-Augmented Generation (CAG) with Google Gemini.
- Interactive Gradio web interface.
- High-accuracy disease prediction with interpretable outputs.

---

# System Architecture

The overall workflow of the proposed framework consists of the following stages:

1. Plant leaf image upload.
2. Image preprocessing.
3. Disease classification using MobileNetV2.
4. Grad-CAM visualization generation.
5. Nitrogen level input.
6. Causal inference using EconML.
7. Context preparation.
8. Google Gemini recommendation generation.
9. Final disease prediction, visualization, and treatment recommendations displayed through Gradio.

---

# Technologies Used

| Category | Technology |
|-----------|------------|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| CNN Backbone | MobileNetV2 |
| Explainable AI | Grad-CAM |
| Federated Learning | Flower (FedAvg) |
| Causal Inference | EconML |
| Hyperparameter Optimization | Optuna |
| Large Language Model | Google Gemini 2.5 Flash |
| User Interface | Gradio |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Computer Vision | OpenCV |
| Machine Learning | Scikit-learn |

---

# Dataset

The project is trained using the **PlantVillage** dataset.

Dataset characteristics:

- 14 plant species
- 38 disease categories
- Original Dataset: 54,305 images
- Augmented Dataset: 100,308 images
- Image Size: 224 × 224 pixels
- Training Split: 80%
- Validation Split: 20%

The dataset was augmented to improve model generalization and reduce overfitting before training the MobileNetV2 model.

---

# Project Structure

```text
LLM-Driven-Explainable-Federated-Learning-for-Plant-Health-Monitoring/

│
├── docs/
│   ├── Plant_Health_Monitoring_System.pdf
│   └── System_Architecture.png
│
├── interface_images/
│
├── saved-models/
│   ├── best_plant_model.h5
│   └── final_plant_model.h5
│
├── Federated-Learning-Implementation/
│   ├── client/
│   ├── server/
│   ├── FL_docs/
│   ├── Saved-models/
│   ├── fl_server.py
│   ├── model.py
│   ├── Dataset_Split.ipynb
│   └── fl_results.csv
│
├── augmentation.ipynb
├── Csv Dataset Creation.ipynb
├── Econ-ML.ipynb
├── Plant-Health-Monitoring-System.ipynb
│
├── llm_performance_analysis.csv
├── optuna_results.csv
├── Optuna_Results.xlsx
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore

```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/your-username/LLM-Driven-Explainable-Federated-Learning-for-Plant-Health-Monitoring.git
```

Move into the project directory:

```bash
cd LLM-Driven-Explainable-Federated-Learning-for-Plant-Health-Monitoring
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Project

Launch the primary notebook:

```
Plant-Health-Monitoring-System.ipynb
```

To execute the Federated Learning implementation:

1. Start the Flower server.
2. Launch Client 1.
3. Launch Client 2.
4. Wait for all communication rounds to complete.
5. The global model and performance metrics are automatically saved.

---

# Methodology

The proposed framework follows a multi-stage pipeline that integrates Deep Learning, Explainable AI, Federated Learning, Causal Inference, and Large Language Models into a unified plant health monitoring system.

The overall workflow consists of:

1. Image Acquisition
2. Image Preprocessing
3. Disease Classification
4. Explainable AI
5. Federated Learning
6. Hyperparameter Optimization
7. Causal Inference
8. Context-Augmented Recommendation Generation
9. Gradio Deployment

Each component contributes to improving the transparency, accuracy, privacy, and practical usability of the proposed system.

---

# Image Preprocessing

Before model training, all images undergo preprocessing to ensure consistency and improve learning performance.

The preprocessing pipeline includes:

- Image resizing to **224 × 224** pixels
- Pixel normalization
- Data augmentation
- Dataset splitting into training and validation sets

Data augmentation techniques include:

- Rotation
- Horizontal Flip
- Vertical Flip
- Zoom
- Width Shift
- Height Shift
- Shear Transformation

These augmentations increase dataset diversity and help reduce overfitting during training.

---

# Deep Learning Model

Plant disease classification is performed using **MobileNetV2**, a lightweight convolutional neural network based on depthwise separable convolutions.

Transfer Learning is employed by utilizing ImageNet pre-trained weights while replacing the final classification layer with a custom classifier suitable for the PlantVillage dataset.

The custom classification head consists of:

- Global Average Pooling
- Dense Layer
- Dropout Layer
- Softmax Output Layer

The model predicts one of the **38 plant disease classes**.

---

# Hyperparameter Optimization

To improve classification performance, **Optuna** is used for automated hyperparameter optimization.

The optimization process searches for the best combination of:

- Learning Rate
- Dropout Rate
- Dense Layer Size

Multiple optimization trials are executed, and the best-performing configuration is selected based on validation accuracy.

---

# Explainable AI (Grad-CAM)

To improve transparency and interpretability, the project integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

Grad-CAM generates heatmaps highlighting the image regions that contribute most to the predicted disease class.

This enables users to:

- Understand why a prediction was made.
- Visualize infected leaf regions.
- Improve confidence in AI-assisted diagnosis.

Instead of functioning as a black-box model, the system provides interpretable visual evidence supporting every prediction.

---

# Federated Learning

The project implements **Federated Learning** using the **Flower (flwr)** framework to enable collaborative model training while preserving data privacy.

Unlike centralized learning, raw plant images never leave individual client devices.

Each client performs local model training using its own dataset and shares only model parameters with the central server.

The server aggregates these parameters using the **FedAvg (Federated Averaging)** algorithm to update the global model.

---

# Federated Learning Workflow

The complete federated learning process follows these steps:

1. Server initializes the global MobileNetV2 model.
2. Clients connect through ZeroTier.
3. Global model weights are distributed.
4. Each client performs local training.
5. Updated model weights are transmitted to the server.
6. FedAvg aggregates client updates.
7. The global model is updated and saved.
8. The process repeats for multiple communication rounds.

This approach enables distributed learning while maintaining data privacy and reducing communication overhead.

---

# Federated Learning Components

## Server

The Flower server coordinates the entire federated learning process.

Its responsibilities include:

- Initializing the global model.
- Sending model weights to connected clients.
- Receiving locally trained model parameters.
- Aggregating updates using FedAvg.
- Saving the global model after each communication round.
- Logging training accuracy and loss.

---

## Client 1

Client 1 trains the MobileNetV2 model locally using its own dataset.

The client:

- Receives global weights.
- Performs local training.
- Evaluates model performance.
- Sends updated weights back to the server.

Raw images remain on the client device throughout the training process.

---

## Client 2

Client 2 performs the same operations using an independent dataset.

Training on multiple clients introduces greater data diversity while ensuring privacy-preserving collaborative learning.

---

# ZeroTier Integration

ZeroTier is used as the networking layer for distributed federated learning.

It creates a secure virtual private network connecting the server and clients across different machines.

Using ZeroTier enables Flower's gRPC communication without requiring complex network configuration or port forwarding.

---

# Causal Inference

Beyond disease classification, the proposed framework incorporates **causal analysis** using **EconML's Double Machine Learning (DML)**.

The causal model estimates the effect of nitrogen levels on disease occurrence while accounting for confounding environmental variables.

Environmental factors considered include:

- Nitrogen
- Temperature
- Humidity
- Rainfall
- Soil pH

The generated causal insights assist users in understanding how nitrogen management may influence plant disease risk.

---

# Large Language Model Integration

The recommendation system is powered by **Google Gemini 2.5 Flash**.

Rather than generating generic responses, the framework follows a **Context-Augmented Generation (CAG)** approach.

The LLM receives structured contextual information including:

- Predicted disease
- Prediction confidence
- Grad-CAM interpretation
- Nitrogen level
- Causal inference results

Using this information, Gemini generates comprehensive recommendations for disease management.

---

# AI-Generated Recommendations

The generated recommendations include:

- Disease overview
- Possible causes
- Visible symptoms
- Organic treatment methods
- Chemical treatment methods
- Prevention strategies
- Nitrogen management guidance
- Best farming practices

The recommendations are dynamically generated based on the model prediction and contextual information.

---

# Gradio Web Interface

The complete framework is deployed through an interactive **Gradio** web interface.

Users can:

- Upload a plant leaf image.
- Enter nitrogen level.
- Predict plant disease.
- View Grad-CAM heatmaps.
- Receive AI-generated treatment recommendations.

The web interface integrates all project components into a single user-friendly application.

---

# Experimental Results

The proposed framework demonstrates strong performance across disease classification, explainable AI, federated learning, causal inference, and AI-powered recommendation generation.

The MobileNetV2 model was trained using transfer learning on the augmented PlantVillage dataset and achieved high validation accuracy while maintaining computational efficiency.

---

# Performance Summary

| Metric | Result |
|----------|---------|
| Dataset | PlantVillage |
| Plant Species | 14 |
| Disease Classes | 38 |
| Original Images | 54,305 |
| Augmented Images | 100,308 |
| Image Resolution | 224 × 224 |
| Training Split | 80% |
| Validation Split | 20% |
| Best Validation Accuracy | **95.25%** |
| Federated Learning Accuracy | **93.09%** |

---

# Explainable AI Results

Grad-CAM successfully highlights the regions of plant leaves that contribute most to disease prediction.

The generated activation maps improve model interpretability by allowing users to visualize infected regions and understand the reasoning behind each prediction.

This enhances trust in AI-assisted plant disease diagnosis and supports more informed decision-making.

---

# Federated Learning Results

The Federated Learning framework enables collaborative model training across multiple clients without transferring raw plant images.

The implementation includes:

- Flower (flwr) Framework
- FedAvg Aggregation
- MobileNetV2 Backbone
- Local Client Training
- Secure Model Weight Sharing
- Global Model Aggregation

After multiple communication rounds, the federated model achieved an overall accuracy of **93.09%**, demonstrating that privacy-preserving collaborative learning can maintain strong predictive performance.

---

# Causal Inference Results

The project incorporates Double Machine Learning (DML) using EconML to estimate the causal impact of nitrogen levels on plant disease occurrence.

The estimated Average Treatment Effect (ATE) is:

**ATE = -0.0757**

This indicates that higher nitrogen levels are associated with an average reduction of approximately **7.57%** in disease probability after accounting for confounding environmental variables.

The causal analysis provides additional decision support beyond conventional disease classification.

---

# Large Language Model Results

Google Gemini 2.5 Flash is integrated using a Context-Augmented Generation (CAG) approach.

Based on the predicted disease, Grad-CAM interpretation, nitrogen level, and causal inference results, the system generates personalized recommendations including:

- Disease description
- Possible causes
- Visible symptoms
- Organic treatment methods
- Chemical treatment methods
- Prevention strategies
- Nitrogen management recommendations
- Best agricultural practices

This enables the framework to provide context-aware decision support rather than generic responses.

---

# Project Outputs

The system produces the following outputs:

- Plant disease prediction
- Prediction confidence
- Grad-CAM visualization
- Federated learning global model
- Causal inference analysis
- AI-generated treatment recommendations
- Interactive Gradio interface

---

# Future Scope

The proposed framework can be extended in several directions:

- Integration of real-time IoT sensor data
- Support for additional crop species and diseases
- Edge deployment on mobile and embedded devices
- Multilingual recommendation support
- Real-time weather data integration
- Drone and UAV-based crop monitoring
- Cloud-based federated learning infrastructure
- Integration with precision agriculture platforms

---

# Repository Contents

This repository includes:

- Source code
- Jupyter notebooks
- Trained deep learning models
- Federated Learning implementation
- Documentation
- Experimental results
- Performance analysis
- Project report
- Interface images

Large datasets are excluded from the repository due to GitHub storage limitations. Refer to the original PlantVillage dataset for training data.

---

# Citation

If you use this project for research or academic purposes, please cite the corresponding project report.

---

# Author

**Abhitosh Samal**

Bachelor of Technology (Computer Science and Engineering)

Artificial Intelligence, Machine Learning, Deep Learning and Generative-AI Enthusiast.

---

# License

This project is released under the **MIT License**.

See the `LICENSE` file for more information.

---

# Acknowledgements

The development of this project was supported by the following open-source libraries and frameworks:

- TensorFlow
- Keras
- Flower
- EconML
- Optuna
- Google Gemini
- Gradio
- Scikit-learn
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn

Special thanks to the PlantVillage dataset contributors for providing a comprehensive benchmark dataset for plant disease classification research.