
import pandas as pd
from pathlib import Path

data_path = Path("data/raw")

train_df = pd.read_csv(
    data_path / "UNSW_NB15_training-set.csv"
)

test_df = pd.read_csv(
    data_path / "UNSW_NB15_testing-set.csv"
)

print("===== CYBERSENTRA AI =====")

print("\n1. Training data shape:")
print(train_df.shape)

print("\n2. Attack categories in training data:")
print(train_df["attack_cat"].value_counts())

print("\n3. Normal vs Attack traffic (training):")
print(train_df["label"].value_counts().rename(
    index={0: "Normal", 1: "Attack"}
))

print("\n4. Missing values in training data:")
print(train_df.isnull().sum().sum())

print("\n5. Duplicate rows in training data:")
print(train_df.duplicated().sum())

print("\n6. Testing data shape:")
print(test_df.shape)
