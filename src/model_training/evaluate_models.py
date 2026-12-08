
from pathlib import Path
import json
import joblib
import pandas as pd

from scipy.sparse import load_npz

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT/"datasets"/"UNSW-NB15"/"processed"
MODEL_DIR = PROJECT_ROOT/"saved_models"/"trained_models"
REPORT_DIR = PROJECT_ROOT/"reports"/"model_evaluation"


def load_labels(path):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if "target" in df.columns:
        return df["target"]
    return df.iloc[:, 0]


def evaluate_task(task):

    print("=" * 50)
    print("FINAL TEST:", task.upper())
    print("=" * 50)

    data_folder = PROCESSED_DIR / task
    x_test = load_npz(data_folder / "x_test.npz")
    y_test = load_labels(data_folder / "y_test.csv")

    if x_test.shape[0] != len(y_test):
        raise ValueError("Test features and labels do not match.")

    # Select the best model based on validation results.
    comparison = pd.read_csv(REPORT_DIR/task/"model_comparison.csv")

    best_model_name = comparison.sort_values("f1_macro",ascending=False).iloc[0]["model"]

    print("Selected model:", best_model_name)

    model = joblib.load(MODEL_DIR/task/f"{best_model_name}.joblib")

    if task == "multiclass":

        encoder = joblib.load(MODEL_DIR/task/"label_encoder.joblib")
        y_test = encoder.transform(y_test.astype(str))

    else:

        y_test = pd.to_numeric(y_test).astype(int)

    predictions = model.predict(x_test)

    results = {
        "task": task,
        "selected_model": best_model_name,

        "accuracy": float(accuracy_score(y_test, predictions)),

        "precision_macro": float(
            precision_score( y_test, predictions, average="macro", zero_division=0)
        ),

        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),

        "f1_macro": float(
            f1_score( y_test, predictions, average="macro", zero_division=0 )
        )
    }
    
    print("="*80)
    print("FINAL TEST RESULTS")

    for key, value in results.items():
        print(f"{key}: {value}")

    report = classification_report( y_test, predictions, output_dict=True, zero_division=0)

    output_folder = REPORT_DIR / task

    with open( output_folder/"final_test_report.json","w") as file:
        json.dump(report, file, indent=4)

    pd.DataFrame(confusion_matrix(y_test, predictions)).to_csv(
        output_folder / "final_test_confusion_matrix.csv",
        index=False
    )
    print("="*80)
    print("Final test report saved.")


if __name__ == "__main__":
    evaluate_task("binary")
    evaluate_task("multiclass")
