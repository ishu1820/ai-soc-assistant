# main execution script
'''
What will this file do?
1. Load the original training and testing CSVs.
2. Clean the raw data.
3. Prepare binary classification data.
4. Prepare multiclass classification data.
5. Split official training data into training and validation sets.
6. Fit preprocessing on training data only.
7. Transform validation and official testing data.
8. Save processed datasets.
9. Save preprocessing objects using Joblib.
'''


from pathlib import Path
import pandas as pd
import numpy as np
import json
import joblib

from sklearn.model_selection import train_test_split
from scipy.sparse import save_npz, csr_matrix

from feature_utils import clean_raw_data, prepare_binary_target, prepare_multiclass_target

from preprocessing_pipeline import build_preprocessor

# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR =(PROJECT_ROOT/"datasets"/"UNSW-NB15"/"raw")
PROCESSED_DIR =(PROJECT_ROOT/"datasets"/"UNSW-NB15"/"processed")

MODEL_DIR =(PROJECT_ROOT/"saved_models"/"preprocessors")
REPORT_DIR =(PROJECT_ROOT/"reports"/"preprocessing")

for directory in [PROCESSED_DIR,MODEL_DIR,REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# 2. LOAD DATASETS

def load_datasets():

    train_path = RAW_DIR/"UNSW_NB15_training-set.csv"
    test_path = RAW_DIR/"UNSW_NB15_testing-set.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("---- ORIGINAL DATASET INFORMATION ----")
    print("Training:", train_df.shape)
    print("Testing:", test_df.shape)

    return train_df, test_df


# 3. SAVE PROCESSED MATRICES

def save_matrix(matrix, path):

    matrix = csr_matrix(matrix)
    save_npz(path, matrix)


# 4. PROCESS ONE CLASSIFICATION TASK

def process_task(task_name,x_train_full,y_train_full,x_test,y_test,numeric_cols,categorical_cols):

    print("=" * 80)
    print(f"PROCESSING {task_name.upper()} CLASSIFICATION")
    print("=" * 80)

    output_dir = PROCESSED_DIR/task_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # A. ALIGN TEST FEATURES

    x_test = x_test.reindex(columns=x_train_full.columns)

    # B. TRAIN-VALIDATION SPLIT

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,y_train_full,test_size=0.20,random_state=42,stratify=y_train_full
    )
    print("="*80)
    print("SPLIT INFORMATION")
    print("Training:", x_train.shape)
    print("Validation:", x_val.shape)
    print("Testing:", x_test.shape)

    # C. BUILD PREPROCESSOR

    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        scale_numeric=True
    )

    # D. FIT ONLY ON TRAINING DATA

    x_train_processed = preprocessor.fit_transform( x_train)

    # E. TRANSFORM VALIDATION AND TEST

    x_val_processed = preprocessor.transform(x_val)

    x_test_processed = preprocessor.transform(x_test)
    
    print("="*80)
    print("PROCESSED DATA SHAPES")

    print("Training:", x_train_processed.shape)
    print("Validation:", x_val_processed.shape)
    print("Testing:", x_test_processed.shape)

    # F. SAVE PROCESSED MATRICES

    save_matrix(x_train_processed,output_dir/"x_train.npz")
    save_matrix(x_val_processed,output_dir/"x_val.npz")
    save_matrix(x_test_processed,output_dir/"x_test.npz")

    # G. SAVE TARGET LABELS

    y_train.to_csv(
        output_dir/"y_train.csv",
        index=False,
        header=["target"]
    )

    y_val.to_csv(
        output_dir/"y_val.csv",
        index=False,
        header=["target"]
    )

    y_test.to_csv(
        output_dir/"y_test.csv",
        index=False,
        header=["target"]
    )

    # H. SAVE PREPROCESSING PIPELINE

    joblib.dump(preprocessor,MODEL_DIR/f"{task_name}_preprocessor.joblib")

    # I. SAVE FEATURE NAMES

    feature_names = (preprocessor.get_feature_names_out().tolist())

    with open(output_dir/"feature_names.json","w") as file:

        json.dump(
            feature_names,
            file,
            indent=4
        )

    # J. SAVE CLASS DISTRIBUTION

    class_distribution = {
        "training": y_train.value_counts().to_dict(),
        "validation": y_val.value_counts().to_dict(),
        "testing": y_test.value_counts().to_dict()
    }

    with open(output_dir/"class_distribution.json","w") as file:

        json.dump(
            class_distribution,
            file,
            indent=4
        )
    print("="*80)
    print("--- CLASS DISTRIBUTION ---")

    print("Training:")
    print(y_train.value_counts())

    print("Validation:")
    print(y_val.value_counts())

    print("Testing:")
    print(y_test.value_counts())

    print(f"\n{task_name.upper()} PROCESSING COMPLETED!")


# 5. MAIN EXECUTION

def main():
    # Load raw datasets
    train_df, test_df = load_datasets()

    # Clean raw datasets
    train_df = clean_raw_data(train_df)
    test_df = clean_raw_data(test_df)
    
    print("="*80)
    print("--- RAW DATA CLEANING COMPLETED ---")

    # BINARY CLASSIFICATION
    x_train_binary, y_train_binary, num_cols, cat_cols =(prepare_binary_target(train_df))
    x_test_binary, y_test_binary, _, _ = (prepare_binary_target(test_df))

    process_task(
        task_name="binary",
        x_train_full=x_train_binary,
        y_train_full=y_train_binary,
        x_test=x_test_binary,
        y_test=y_test_binary,
        numeric_cols=num_cols,
        categorical_cols=cat_cols
    )

    # MULTICLASS CLASSIFICATION

    x_train_multi, y_train_multi, num_cols, cat_cols =(prepare_multiclass_target(train_df))
    x_test_multi, y_test_multi, _, _ = (prepare_multiclass_target(test_df))

    process_task(
        task_name="multiclass",
        x_train_full=x_train_multi,
        y_train_full=y_train_multi,
        x_test=x_test_multi,
        y_test=y_test_multi,
        numeric_cols=num_cols,
        categorical_cols=cat_cols
    )

    print("=" * 60)
    print("UNSW-NB15 PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
