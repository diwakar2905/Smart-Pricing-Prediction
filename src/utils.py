# Download helper for images. This is a robust downloader with retries.
import os
import time
import requests
from tqdm import tqdm


def def download_image(url, path, timeout=10, max_retries=3):
    headers = {'User-Agent': 'Mozilla/5.0'}
    attempt = 0
    while attempt < max_retries:
        try:
            r = requests.get(url, timeout=timeout, headers=headers)
            if r.status_code == 200:
                with open(path, 'wb') as f:
                    f.write(r.content)
                return True
            else:
                attempt += 1
                time.sleep(1 + attempt)
        except Exception:
            attempt += 1
            time.sleep(1 + attempt)
    return False


def download_images_from_df(df, url_col='image_link', id_col='sample_id', out_dir='dataset/images', suffix='jpg'):
    os.makedirs(out_dir, exist_ok=True)
    rows = list(df[[id_col, url_col]].itertuples(index=False, name=None))
    for sid, url in tqdm(rows, total=len(rows)):
        if not isinstance(url, str) or url.strip() == '':
            continue
        filename = f"{sid}.{suffix}"
        path = os.path.join(out_dir, filename)
        if os.path.exists(path):
            continue
        success = download_image(url, path)
        if not success:
            # leave missing images; extractor can handle missing files
            continue