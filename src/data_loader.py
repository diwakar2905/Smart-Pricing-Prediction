import pandas as pd


def def load_data(train_path='dataset/train.csv', test_path='dataset/test.csv'):
    """Load train and test CSVs. Returns (train_df, test_df).
    If train_path is None, returns (None, test_df).
    """
    train_df = None
    if train_path is not None:
        train_df = pd.read_csv(train_path)
    test_df = None
    if test_path is not None:
        test_df = pd.read_csv(test_path)
    return train_df, test_df