import re
import numpy as np
import pandas as pd


def def extract_ipq(text: str) -> float:
    """Extract Item Pack Quantity (IPQ) from catalog_content-like text.
    Returns float (default 1.0 when not found).
    """
    if pd.isna(text) or not isinstance(text, str):
        return 1.0
    s = text
    # common patterns: "Pack of 6", "6 pack", "IPQ 2", "12 Count", "2 x 6"
    patterns = [r'(?:pack of|pack)\s*(?:[:\-])?\s*(\d+)',
                r'(\d+)\s*(?:count|cnt|pcs|pieces)',
                r'ipq\s*[:\-]?\s*(\d+)',
                r'(\d+)\s*[x×]\s*(\d+)',
                r'(\d+)\s*-\s*pack']
    for p in patterns:
        m = re.search(p, s, flags=re.I)
        if m:
            try:
                if len(m.groups()) == 2 and m.group(2) is not None:
                    return float(int(m.group(1)) * int(m.group(2)))
                return float(int(m.group(1)))
            except Exception:
                continue
    # fallback: if there is standalone small integer like '2pk' or '2 pk'
    m = re.search(r'(\d{1,3})\s*(?:pk|pack|pcs|pieces|ct)', s, flags=re.I)
    if m:
        try:
            return float(int(m.group(1)))
        except Exception:
            pass
    return 1.0


def create_basic_features(df, text_col='catalog_content'):
    """Return DataFrame of numeric features derived from the text column."""
    df_local = df.copy()
    df_local[text_col] = df_local[text_col].fillna('').astype(str)
    df_local['ipq'] = df_local[text_col].apply(extract_ipq)
    df_local['text_length'] = df_local[text_col].str.len().fillna(0).astype(float)
    df_local['num_digits'] = df_local[text_col].apply(lambda s: len(re.findall(r'\d+', s))).astype(float)
    df_local['num_tokens'] = df_local[text_col].str.split().apply(lambda x: len(x) if isinstance(x, list) else 0).astype(float)
    return df_local[['ipq', 'text_length', 'num_digits', 'num_tokens']]