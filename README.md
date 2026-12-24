# Multi-Disease Risk Prediction System

## Project Overview

The Multi-Disease Risk Prediction System is a machine learning project that predicts different disease categories based on user-provided health information.

The system uses machine learning classification algorithms to identify possible disease categories, including Diabetes, Hypertension, and Hyperlipidemia, along with their combinations.

A Streamlit web application provides a simple and interactive interface for entering health information and viewing prediction results.

## Disease Categories

The system predicts the following eight categories:

| Code | Disease Category |
|---|---|
| N | Normal (No Disease) |
| DI | Diabetes |
| HT | Hypertension |
| HY | Hyperlipidemia |
| DI_HY | Diabetes + Hyperlipidemia |
| DI_HT | Diabetes + Hypertension |
| HT_HY | Hypertension + Hyperlipidemia |
| DI_HT_HY | Diabetes + Hypertension + Hyperlipidemia |

## Machine Learning Algorithms

The following classification algorithms are implemented and compared:

- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Logistic Regression

The model with the highest accuracy is selected and saved for prediction.

## Dataset Source

The dataset used in this project is obtained from Mendeley Data.

**Dataset Link:**  
https://data.mendeley.com/datasets/6vnkkf5hv3/1

## Pre-trained Models

The trained machine learning model and preprocessing files are hosted on Hugging Face to avoid uploading large model files to GitHub.

**Hugging Face Repository:**

https://huggingface.co/alihaider115/Multi-Disease-Risk-Prediction-Models

The Streamlit application downloads the required model files directly from Hugging Face during execution.

The repository contains the following files:

- best_model.pkl
- label_encoder.pkl
- scaler.pkl
- feature_columns.pkl
- best_model_name.pkl
- input_metadata.pkl

## Project Structure

```text
Multi-Disease-Risk-Prediction/
│
├── dataset/
│   └── Data Warehouse Multiclass.csv
│
├── output/
│   ├── model_accuracy.csv
│   ├── model_accuracy.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:** The trained model files are stored separately on Hugging Face and are not included in the GitHub repository.

## Installation

1. Clone or download this repository.
2. Open the project folder in your terminal.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

## Model Training

To train and compare the machine learning models, run:

```bash
python train_model.py
```

The best-performing model and preprocessing files will be saved in the local `models` folder.

## Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application downloads the required pre-trained model files from Hugging Face and loads them for prediction.

Open the local URL displayed in your terminal to access the application.

## Application Features

- Interactive health information input form.
- Prediction of eight disease categories.
- Automatic selection of the best-performing model.
- Prediction probability display.
- Model accuracy comparison.
- Confusion matrix visualization.
- Classification report.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Hugging Face Hub
- Pickle

## Author

**Ali Haider**

BS Artificial Intelligence  
SZABIST Islamabad