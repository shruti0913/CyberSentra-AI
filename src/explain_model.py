import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from scipy import sparse

# Project paths
DATA_DIR = Path("data/raw")
MODEL_PATH = Path("models/cybersentra_model.joblib")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading CyberSentra AI model...")

# Load trained model and test dataset
model = joblib.load(MODEL_PATH)

test_df = pd.read_csv(
    DATA_DIR / "UNSW_NB15_testing-set.csv"
)

# Separate features from target columns
X_test = test_df.drop(
    columns=["label", "attack_cat", "id"]
)

# Use a small sample for faster SHAP calculation
X_sample = X_test.sample(
    n=min(200, len(X_test)),
    random_state=42
)

print("Preparing input features...")

# Get preprocessing and classifier steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Transform the original features
X_transformed = preprocessor.transform(X_sample)

# Handle sparse matrices correctly
if sparse.issparse(X_transformed):
    X_transformed = X_transformed.toarray()

# Ensure the transformed data is a 2D array
X_transformed = pd.DataFrame(X_transformed)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

print("Transformed data shape:", X_transformed.shape)
print("Feature names count:", len(feature_names))

# Validate dimensions before creating the final DataFrame
if X_transformed.shape[1] != len(feature_names):
    raise ValueError(
        "Feature count mismatch: transformed data has "
        f"{X_transformed.shape[1]} columns, but "
        f"{len(feature_names)} feature names were generated. "
        "Check the preprocessor output."
    )

X_transformed.columns = feature_names

print("Calculating SHAP explanations...")

# Explain the Random Forest classifier
explainer = shap.TreeExplainer(classifier)
shap_values = explainer.shap_values(X_transformed)

# Support common SHAP output formats
if isinstance(shap_values, list):
    attack_shap_values = shap_values[1]
elif getattr(shap_values, "ndim", 0) == 3:
    # Newer SHAP versions may return:
    # samples x features x classes
    attack_shap_values = shap_values[:, :, 1]
else:
    attack_shap_values = shap_values

# Validate SHAP output dimensions
if attack_shap_values.shape[1] != X_transformed.shape[1]:
    raise ValueError(
        "SHAP output feature count does not match input feature count. "
        f"SHAP shape: {attack_shap_values.shape}; "
        f"input shape: {X_transformed.shape}"
    )

print("Creating SHAP summary plot...")

# Generate and save the SHAP summary plot
shap.summary_plot(
    attack_shap_values,
    X_transformed,
    show=False,
    max_display=15
)

plt.title("CyberSentra AI - SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Calculate global feature importance
importance = abs(attack_shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": importance
}).sort_values(
    "mean_abs_shap",
    ascending=False
)

# Save feature importance ranking
importance_df.to_csv(
    REPORT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTop 10 influential features:")
print(importance_df.head(10).to_string(index=False))

print("\nSHAP analysis complete!")
print("Graph: reports/shap_summary.png")
print("Feature report: reports/shap_feature_importance.csv")
