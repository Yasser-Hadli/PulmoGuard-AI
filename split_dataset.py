
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

df = pd.read_csv("Dataset/train-rle.csv")
df.columns = df.columns.str.strip()
df["positive"] = df["EncodedPixels"].fillna("-1").astype(str).str.strip().ne("-1")

images = df.groupby("ImageId", as_index=False)["positive"].max()

train, reste = train_test_split(
    images, test_size=0.30, stratify=images["positive"], random_state=42
)
val, test = train_test_split(
    reste, test_size=0.50, stratify=reste["positive"], random_state=42
)

Path("splits").mkdir(exist_ok=True)

for nom, data in [("train", train), ("val", val), ("test", test)]:
    data.to_csv(f"splits/{nom}.csv", index=False)
    print(nom, len(data), "images,", data["positive"].sum(), "positives")
