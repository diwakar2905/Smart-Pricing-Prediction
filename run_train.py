"""
Run training pipeline.
Usage:
    python run_train.py

This will train TF-IDF + LightGBM pipeline and save artifacts under outputs/models/.
"""
from src.model_train import train_pipeline

if __name__ == '__main__':
    # set use_images=True and provide image_folder path if you have downloaded images
    train_pipeline(train_csv='dataset/train.csv',
                   vec_out='outputs/models/tfidf.joblib',
                   models_out='outputs/models/lgb_models.joblib',
                   n_splits=5,
                   use_images=False,
                   image_folder=None)