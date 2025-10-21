"""
Run prediction using saved models.
Usage:
    python run_predict.py

Produces outputs/test_out.csv
"""
from src.predict import predict_test

if __name__ == '__main__':
    predict_test(test_csv='dataset/test.csv',
                 vec_path='outputs/models/tfidf.joblib',
                 models_path='outputs/models/lgb_models.joblib',
                 out_path='outputs/test_out.csv',
                 use_images=False,
                 image_folder=None)