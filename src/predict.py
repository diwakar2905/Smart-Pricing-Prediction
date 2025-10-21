import os
import numpy as np
import joblib
from scipy import sparse

from data_loader import load_data
from text_preprocessing import clean_text
from features import create_basic_features


def load_models(vec_path='outputs/models/tfidf.joblib', models_path='outputs/models/lgb_models.joblib'):
    vec = joblib.load(vec_path)
    models = joblib.load(models_path)
    return vec, models


def predict_test(test_csv='dataset/test.csv',
                 vec_path='outputs/models/tfidf.joblib',
                 models_path='outputs/models/lgb_models.joblib',
                 out_path='outputs/test_out.csv',
                 use_images=False,
                 image_folder=None):
    _, test_df = load_data(train_path=None, test_path=test_csv)
    test_df['clean_text'] = test_df['catalog_content'].fillna('').astype(str).apply(clean_text)

    vec, models = load_models(vec_path=vec_path, models_path=models_path)
    X_text = vec.transform(test_df['clean_text'])

    num_feats_df = create_basic_features(test_df, text_col='catalog_content')
    num_feats = num_feats_df.values.astype(float)
    X = sparse.hstack([X_text, sparse.csr_matrix(num_feats)])

    if use_images and image_folder is not None:
        from image_features import extract_resnet50_embeddings
        image_paths = [os.path.join(image_folder, f"{sid}.jpg") for sid in test_df['sample_id']]
        img_embeddings = extract_resnet50_embeddings(image_paths)
        X = sparse.hstack([X, sparse.csr_matrix(img_embeddings)])

    # average predictions from models (folds)
    preds_log = np.zeros(X.shape[0], dtype=float)
    for m in models:
        preds_log += m.predict(X, num_iteration=m.best_iteration)
    preds_log /= len(models)

    preds = np.expm1(preds_log)
    preds = np.maximum(0.0, preds)

    out_df = test_df[['sample_id']].copy()
    out_df['price'] = preds
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print("Saved predictions to:", out_path)
    return out_df