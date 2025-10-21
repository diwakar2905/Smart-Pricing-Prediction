# Smart Pricing Prediction

This project contains a machine learning pipeline to predict product prices based on their catalog descriptions and, optionally, their images. It uses a combination of text features (TF-IDF), engineered numerical features, and deep learning-based image embeddings, which are then fed into a LightGBM model.

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
  - [1. Data Preparation](#1-data-preparation)
  - [2. (Optional) Download Images](#2-optional-download-images)
  - [3. Train the Model](#3-train-the-model)
  - [4. Make Predictions](#4-make-predictions)
- [Workflow Overview](#workflow-overview)

## Features

*   **Text Feature Extraction**: Cleans and vectorizes product catalog descriptions using TF-IDF.
*   **Feature Engineering**: Creates insightful numerical features from text, such as:
    *   Item Pack Quantity (IPQ)
    *   Text length
    *   Number of digits
    *   Token count
*   **Image Embeddings (Optional)**: Extracts deep features from product images using a pre-trained ResNet50 model.
*   **Robust Modeling**: Uses LightGBM, a high-performance gradient boosting framework.
*   **Cross-Validation**: Employs K-Fold cross-validation for robust training and evaluation.
*   **Evaluation**: Measures model performance using the Symmetric Mean Absolute Percentage Error (SMAPE).
*   **Modular Code**: The pipeline is split into logical modules for data processing, feature extraction, training, and prediction.

## Project Structure

```
smart_pricing/
├── dataset/
│   ├── train.csv
│   └── test.csv
├── images/
│   ├── {sample_id_1}.jpg
│   └── ...
├── outputs/
│   ├── models/
│   │   ├── tfidf.joblib
│   │   └── lgb_models.joblib
│   └── test_out.csv
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── image_features.py
│   ├── model_train.py
│   ├── predict.py
│   └── text_preprocessing.py
├── utils.py
└── README.md
```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd smart_pricing
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required packages:**
    A `requirements.txt` file should be created with the following content.

    *For the core text-based model:*
    ```
    pandas
    numpy
    scikit-learn
    lightgbm
    joblib
    scipy
    tqdm
    ```

    *For the optional image feature extraction:*
    ```
    torch
    torchvision
    Pillow
    ```

    Install them using pip:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Data Preparation

Place your training and testing data in the `dataset/` folder:
-   `dataset/train.csv`: Must contain `sample_id`, `catalog_content`, and `price` columns.
-   `dataset/test.csv`: Must contain `sample_id` and `catalog_content` columns.

### 2. (Optional) Download Images

If your dataset contains image URLs and you want to use image features, you can use the provided utility to download them.

```python
# Example usage of the image downloader in utils.py
from utils import download_images
import pandas as pd

df = pd.read_csv('dataset/train.csv')
image_links = df['image_url_column'].tolist() # Assuming you have a column with image URLs
download_images(image_links, download_folder='images/')
```

### 3. Train the Model

Run the training pipeline. This will process the data, train a model for each of the 5 cross-validation folds, and save the TF-IDF vectorizer and the trained models to the `outputs/models/` directory.

```bash
# To train with only text features
python -c "from src.model_train import train_pipeline; train_pipeline()"

# To train with both text and image features
python -c "from src.model_train import train_pipeline; train_pipeline(use_images=True, image_folder='images/')"
```

### 4. Make Predictions

Use the trained models to generate predictions on the test set. The predictions will be saved to `outputs/test_out.csv`.

```bash
# To predict with only text features
python -c "from src.predict import predict_test; predict_test()"

# To predict with both text and image features
python -c "from src.predict import predict_test; predict_test(use_images=True, image_folder='images/')"
```

## Workflow Overview

1.  **Data Loading**: The `train.csv` and `test.csv` files are loaded into pandas DataFrames.
2.  **Feature Engineering**:
    -   The `catalog_content` text is cleaned (lowercased, non-alphanumerics removed).
    -   Basic numerical features (`ipq`, `text_length`, etc.) are extracted from the raw text.
    -   A TF-IDF matrix is created from the cleaned text to capture word importance.
    -   (Optional) If `use_images` is true, a pre-trained ResNet50 model extracts a 2048-dimension feature vector for each image.
3.  **Training**:
    -   All features (TF-IDF, numerical, and optional image embeddings) are combined into a single sparse matrix.
    -   The target variable `price` is log-transformed (`log1p`) to stabilize variance and handle skewed distribution.
    -   A LightGBM model is trained on this data using 5-fold cross-validation. This results in 5 distinct models.
    -   The TF-IDF vectorizer and the 5 trained models are serialized and saved.
4.  **Inference**:
    -   The saved TF-IDF vectorizer and models are loaded.
    -   The test data undergoes the exact same feature engineering steps as the training data.
    -   Each of the 5 models makes a prediction on the test set.
    -   The predictions are averaged, and the result is inverse-transformed (`expm1`) to get the final price prediction.
    -   The final predictions are saved to a CSV file.