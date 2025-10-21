import os
import numpy as np
import joblib
from sklearn.model_selection import KFold
from scipy import sparse
import lightgbm as lgb

from data_loader import load_data
from text_preprocessing import build_tfidf, clean_text
from features import create_basic_features


def smape(y_true, y_pred, eps=1e-9):
    denom = (np.abs(y_true) + np.abs(y_pred)) + eps
    num = np.abs(y_pred - y_true) * 2.0
    return np.mean(num/denom) * 100.0


def train_pipeline(train_csv='dataset/train.csv',
                   vec_out='outputs/models/tfidf.joblib',
                   models_out='outputs/models/lgb_models.joblib',
                   n_splits=5,
                   use_images=False,
                   image_folder=None):
    os.makedirs(os.path.dirname(vec_out), exist_ok=True)
    os.makedirs(os.path.dirname(models_out), exist_ok=True)

    train_df, _ = load_data(train_path=train_csv, test_path=None)
    assert 'catalog_content' in train_df.columns and 'price' in train_df.columns

    # clean text
    train_df['clean_text'] = train_df['catalog_content'].fillna('').astype(str).apply(clean_text)

    # numeric features
    num_feats_df = create_basic_features(train_df, text_col='catalog_content')
    num_feats = num_feats_df.values.astype(float)

    # tfidf
    X_text, vectorizer = build_tfidf(train_df['clean_text'], max_features=5000)

    # combine text + numeric (sparse + dense -> sparse hstack)
    X = sparse.hstack([X_text, sparse.csr_matrix(num_feats)])

    # image embeddings optional
    img_embeddings = None
    if use_images and image_folder is not None:
        from image_features import extract_resnet50_embeddings
        # prepare image paths in same order as train_df sample_id
        image_paths = [os.path.join(image_folder, f"{sid}.jpg") for sid in train_df['sample_id']]
        img_embeddings = extract_resnet50_embeddings(image_paths)
        # scale? we will add as dense block
        X = sparse.hstack([X, sparse.csr_matrix(img_embeddings)])

    y = np.log1p(train_df['price'].values.astype(float))

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    models = []
    oof = np.zeros(len(train_df))
    fold_smapes = []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        print(f"Training fold {fold+1}/{n_splits}...")
        X_tr = X[tr_idx]
        X_val = X[val_idx]
        y_tr = y[tr_idx]
        y_val = y[val_idx]

        train_set = lgb.Dataset(X_tr, label=y_tr)
        val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)

        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbosity': -1,
            'seed': 42
        }
        bst = lgb.train(params, train_set, num_boost_round=2000, valid_sets=[val_set],
                        callbacks=[lgb.early_stopping(50, verbose=200)])
        models.append(bst)
        val_pred_log = bst.predict(X_val, num_iteration=bst.best_iteration)
        oof[val_idx] = val_pred_log
        val_pred = np.expm1(val_pred_log)
        val_true = np.expm1(y_val)
        fold_score = smape(val_true, val_pred)
        fold_smapes.append(fold_score)
        print(f"Fold {fold+1} SMAPE: {fold_score:.4f}")

    print("CV SMAPE mean:", np.mean(fold_smapes), "std:", np.std(fold_smapes))

    # save vectorizer and models
    joblib.dump(vectorizer, vec_out)
    joblib.dump(models, models_out)
    print("Saved vectorizer to:", vec_out)
    print("Saved models to:", models_out)
    return vectorizer, models