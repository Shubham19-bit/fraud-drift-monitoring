"""Download BAF into data/raw/ (requires Kaggle credentials; run once)."""

from fraudmon.data.download import download_baf

if __name__ == "__main__":
    for path in download_baf():
        print(path)
