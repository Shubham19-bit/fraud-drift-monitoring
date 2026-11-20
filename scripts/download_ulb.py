"""Download the ULB credit-card fraud data into data/raw/ (needs Kaggle credentials; run once)."""

from fraudmon.data.ulb import download_ulb

if __name__ == "__main__":
    for path in download_ulb():
        print(path)
