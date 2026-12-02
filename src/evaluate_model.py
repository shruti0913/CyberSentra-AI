import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Project paths
DATA_DIR = Path("data/raw")
MODEL_PATH = Path("models/cybersentra_model.joblib")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load test dataset and trained model
test_df = pd.read_csv(DATA_DIR / "UNSW_NB15_testing-set.csv")
model = joblib.load(MODEL_PATH)

# Prepare features and actual labels
X_test = test_df.drop(
    columns=["label", "attack_cat", "id"]
)
y_test = test_df["label"]

# Generate predictions
predictions = model.predict(X_test)

# Print evaluation results
accuracy = accuracy_score(y_test, predictions)

print("===== CYBERSENTRA AI EVALUATION =====")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

report = classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Attack"],
    digits=4,
)

print("\nClassification Report:")
print(report)

# Save report
with open(REPORT_DIR / "evaluation_report.txt", "w") as file:
    file.write(f"Accuracy: {accuracy:.4f}\n\n")
    file.write(report)

# Create confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"],
)

plt.title("CyberSentra AI - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

# Save graph
plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("\nEvaluation report saved in reports/evaluation_report.txt")
print("Confusion matrix saved in reports/confusion_matrix.png")
