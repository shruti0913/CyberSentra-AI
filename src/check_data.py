
import pandas as pd
from pathlib import Path

# Dataset file paths
data_path = Path("data/raw")

train_file = data_path / "UNSW_NB15_training-set.csv"
test_file = data_path / "UNSW_NB15_testing-set.csv"

# Load datasets
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

print("===== CYBERSENTRA AI =====")
print("\nTraining Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)

print("\nTraining Dataset Columns:")
print(train_df.columns.tolist())

print("\nFirst 5 Rows of Training Data:")
print(train_df.head())

print("\nMissing Values in Training Data:")
print(train_df.isnull().sum().sum())

print("\n===== DATASET VERIFICATION =====")

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))

print("\nTraining first 3 IDs:")
print(train_df["id"].head(3).tolist())

print("\nTesting first 3 IDs:")
print(test_df["id"].head(3).tolist())

print("\nAre both datasets identical?")
print(train_df.equals(test_df))

print("\nTraining label distribution:")
print(train_df["label"].value_counts())

print("\nTesting label distribution:")
print(test_df["label"].value_counts())
