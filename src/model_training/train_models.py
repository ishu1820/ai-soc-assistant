'''
This script will:
1. Load processed training and validation data.
2. Train all three models.
3. Evaluate them on the validation dataset.
4. Save the trained models.
5. Save validation metrics and classification reports.
'''

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score,recall_score,f1_score,classification_report,confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT/"datasets"/"UNSW-NB15"/"processed"
MODEL_DIR = PROJECT_ROOT/"saved_models"/"trained_models"
REPORT_DIR = PROJECT_ROOT/"reports"/"model_evaluation"

TASKS = ["binary", "multiclass"]

for task in TASKS:
    (MODEL_DIR/ task).mkdir(parents=True, exist_ok=True)
    (REPORT_DIR/task).mkdir(parents=True, exist_ok=True)


# 2. LOAD PROCESSED DATA

def load_labels(path):
    df = pd.read_csv(path)

    # Remove an accidental saved index column
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    # Use the target column if it exists, otherwise use the first remaining column.
    if "target" in df.columns:
        return df["target"]

    return df.iloc[:, 0]


def load_data(task):

    folder = PROCESSED_DIR/task

    x_train = load_npz(folder/"x_train.npz")
    x_val = load_npz(folder/"x_val.npz")

    y_train = load_labels(folder/"y_train.csv")
    y_val = load_labels(folder/"y_val.csv")

    print(f"\n{task.upper()} DATA")
    print("Training features:", x_train.shape)
    print("Validation features:", x_val.shape)
    print("Training labels:", y_train.shape)
    print("Validation labels:", y_val.shape)

    if x_train.shape[0] != len(y_train):
        raise ValueError("Training features and labels do not match.")

    if x_val.shape[0] != len(y_val):
        raise ValueError("Validation features and labels do not match.")

    return x_train, x_val, y_train, y_val


# 3. CREATE MODELS

def create_models(task, number_of_classes):

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs"
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective=(
                "binary:logistic"
                if task == "binary"
                else "multi:softprob"
            ),
            eval_metric=(
                "logloss"
                if task == "binary"
                else "mlogloss"
            ),
            num_class=(
                number_of_classes if task == "multiclass" else None
            ),
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )
    }

    return models


# 4. EVALUATE MODEL

def evaluate_model(model, x_val, y_val, model_name, task):

    predictions = model.predict(x_val)

    results = {
        "model": model_name,
        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        )
    }

    print(f"\n{model_name} VALIDATION RESULTS")
    print("-" * 50)

    for metric, value in results.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    report = classification_report(y_val,predictions,output_dict=True,zero_division=0)

    return results, report, predictions


# 5. TRAIN ALL MODELS

def train_task(task):

    print("=" * 60)
    print(f"TRAINING: {task.upper()}")
    print("=" * 60)

    x_train, x_val, y_train, y_val = load_data(task)

    #Convert multiclass labels to integer IDs.
    label_encoder = None

    if task == "multiclass":

        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(
            y_train.astype(str)
        )

        #Unknown validation labels indicate a dataset mismatch.
        unknown = set(y_val.astype(str)) - set(
            label_encoder.classes_
        )

        if unknown:
            raise ValueError(
                f"Validation contains classes absent from training: {unknown}"
            )

        y_val = label_encoder.transform(
            y_val.astype(str)
        )

        joblib.dump(
            label_encoder,
            MODEL_DIR/task/"label_encoder.joblib"
        )

    else:
        y_train = pd.to_numeric(y_train).astype(int)
        y_val = pd.to_numeric(y_val).astype(int)

        if not set(y_train.unique()).issubset({0, 1}):
            raise ValueError("Binary training labels must be 0 or 1.")

        if not set(y_val.unique()).issubset({0, 1}):
            raise ValueError("Binary validation labels must be 0 or 1.")

    number_of_classes = len(np.unique(y_train))

    models = create_models(task, number_of_classes)

    all_results = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        # Give XGBoost balanced sample weights.
        if model_name == "XGBoost":
            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train
            )

            model.fit(x_train,y_train,sample_weight=sample_weights)

        else:

            model.fit(x_train, y_train)

        # Save trained model
        model_path = MODEL_DIR/task/f"{model_name}.joblib"

        joblib.dump(model, model_path)

        # Evaluate using validation data
        results, report, predictions = evaluate_model( model, x_val, y_val, model_name, task)

        all_results.append(results)

        # Save classification report
        with open(
            REPORT_DIR/task/f"{model_name}_report.json","w") as file:

            json.dump(report, file, indent=4)

        # Save confusion matrix
        cm = confusion_matrix(y_val, predictions)

        np.savetxt(
            REPORT_DIR / task / f"{model_name}_confusion_matrix.csv", cm, delimiter=",", fmt="%d")

        print("Saved model:", model_path)

    # Save model comparison
    results_df = pd.DataFrame(all_results)

    results_df.to_csv( REPORT_DIR / task / "model_comparison.csv", index=False)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))


if __name__ == "__main__":

    for task in TASKS:
        train_task(task)
    print("\nAll model training completed!")
