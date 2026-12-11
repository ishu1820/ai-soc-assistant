
from pathlib import Path
import joblib
import pandas as pd

from scipy.sparse import load_npz

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT / "datasets" / "UNSW-NB15" / "processed"
)

MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "improved_models"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "model_improvement" / "tuning"
)

for task in ["binary", "multiclass"]:
    (MODEL_DIR / task).mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# LOAD LABELS

def load_labels(path):

    df = pd.read_csv(path)

    df = df.loc[
        :, ~df.columns.str.startswith("Unnamed")
    ]

    if "target" in df.columns:
        return df["target"]

    return df.iloc[:, 0]


# STEP 3: HYPERPARAMETER TUNING

def tune_task(task):

    print("\n" + "=" * 80)
    print("TUNING:", task.upper())
    print("=" * 80)
    
    # CHECK IF HYPERTUNED MODEL ALREADY EXISTS

    model_path = (
        MODEL_DIR / task / "RandomForest_Tuned.joblib"
    )

    if model_path.exists():

        print(f"\nTuned {task} model already exists!")
        print("Skipping hyperparameter tuning.")
        print("Existing model:", model_path)

        return

    print(f"\nNo tuned {task} model found.")
    print("Starting hyperparameter tuning...")
    
    # Load original Phase 3 training and validation files

    required_files = [
        DATA_DIR / task / "x_train.npz",
        DATA_DIR / task / "y_train.csv",
        DATA_DIR / task / "x_val.npz",
        DATA_DIR / task / "y_val.csv"
    ]

    for file in required_files:

        if not file.exists():

            raise FileNotFoundError(
                f"\nMissing required file: {file}\n"
                "Check your Phase 3 preprocessing output."
            )

    # Load data

    x_train = load_npz(DATA_DIR/task/"x_train.npz")

    x_val = load_npz(DATA_DIR/task/"x_val.npz")

    y_train = load_labels(DATA_DIR/task/"y_train.csv")

    y_val = load_labels(DATA_DIR/task/"y_val.csv")

    print("\nDataset shapes:")

    print("X train:", x_train.shape)
    print("Y train:", y_train.shape)

    print("X validation:", x_val.shape)
    print("Y validation:", y_val.shape)

    # Check dimensions

    if x_train.shape[0] != len(y_train):
        raise ValueError("Training features and labels do not match.")

    if x_val.shape[0] != len(y_val):
        raise ValueError("Validation features and labels do not match.")

    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Training and validation feature counts differ.")

    # Encode multiclass labels
    if task == "multiclass":

        encoder_path = (PROJECT_ROOT/"saved_models"/"trained_models"/"multiclass"/"label_encoder.joblib")

        encoder = joblib.load(encoder_path)

        y_train = encoder.transform(y_train.astype(str))
        y_val = encoder.transform(y_val.astype(str))

    else:
        y_train = pd.to_numeric(
            y_train
        ).astype(int)

        y_val = pd.to_numeric(
            y_val
        ).astype(int)

        if not set(y_train.unique()).issubset({0, 1}):
            raise ValueError("Binary labels must be 0 or 1.")

    print("\nTraining class distribution:")
    print(pd.Series(y_train).value_counts())

    #CREATE PIPELINE

    pipeline = Pipeline([
        (
            "sampler",
            RandomOverSampler(random_state=42)
        ),
        (
            "model",
            RandomForestClassifier(
                random_state=42,
                n_jobs=1
            )
        )
    ])

    # HYPERPARAMETER SEARCH SPACE
    parameters = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 15, 25, 35],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5]
    }

    # RANDOMIZED SEARCH CV

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=5,
        scoring="f1_macro",
        cv=3,
        verbose=2,
        random_state=42,
        n_jobs=-1,
        refit=True
    )

    print("\nStarting hyperparameter tuning...")

    search.fit(x_train, y_train)

    # GET BEST MODEL

    best_model = search.best_estimator_

    print("\nBest parameters:")
    print(search.best_params_)

    print("\nBest CV Macro F1:")
    print(search.best_score_)

    #VALIDATION

    predictions = best_model.predict(x_val)

    results = {

        "task": task,
        "best_cv_macro_f1": float(
            search.best_score_
        ),
        "validation_accuracy": float(
            accuracy_score(y_val, predictions)
        ),
        "validation_precision_macro": float(
            precision_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "validation_recall_macro": float(
            recall_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "validation_f1_macro": float(
            f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )
        )

    }

    print("\nValidation results:")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nClassification report:")

    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0)
    )

    # SAVE MODEL
    model_path = (MODEL_DIR /task / "RandomForest_Tuned.joblib")

    joblib.dump(best_model, model_path)

    # SAVE REPORTS

    pd.DataFrame([results]).to_csv( REPORT_DIR / f"{task}_tuned_results.csv",index=False)

    pd.DataFrame(search.cv_results_).to_csv(REPORT_DIR/f"{task}_random_forest_search.csv",index=False)

    print("=" * 80)
    print("TUNING COMPLETED:", task.upper())
    print("Model saved:", model_path)
    print("=" * 80)

if __name__ == "__main__":
    tune_task("binary")
    tune_task("multiclass")
