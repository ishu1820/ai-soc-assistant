# Feature selection and data cleaning
import numpy as np
import pandas as pd

#1. CLEAN RAW DATA
def clean_raw_data(df):
    df = df.copy()
    
    categorical_clos = df.select_dtypes(include=["object", "category", "string"]).columns

    for col in categorical_clos:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", np.nan)

    # Convert infinite numerical values to NaN
    numeric_cols = df.select_dtypes(include=np.number).columns

    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf],np.nan)
    
    return df

#2. SEPARATE FEATURES
def extract_features(df):
    excluded_columns = ["id","label","attack_cat"]

    x = df.drop(columns=excluded_columns,errors="ignore").copy()

    # known categorical features in UNSW-NB15
    categorical_clos = ["proto","service","state"]
    categorical_clos = [
        col for col in categorical_clos
        if col in x.columns
    ]

    # Remaining features are numerical
    numeric_cols = [
        col for col in x.columns
        if col not in categorical_clos
    ]

    # Convert numerical features
    for col in numeric_cols:
        x[col] = pd.to_numeric(x[col],errors="coerce")

    return x, numeric_cols, categorical_clos

# 3. PREPARE BINARY TARGET

def prepare_binary_target(df):
    y = pd.to_numeric(df["label"],errors="coerce")

    # Keep only valid binary labels
    valid_mask = y.isin([0, 1])

    x, numeric_cols, categorical_cols = extract_features(df)
    x = x.loc[valid_mask]
    y = y.loc[valid_mask].astype(int)
    print("="*80)
    print("BINARY TARGET INFORMATION")
    print("="*80)
    print("Valid records:",len(y))
    print("Invalid target records:",(~valid_mask).sum())

    print(y.value_counts())
    return x, y, numeric_cols, categorical_cols


# 4. PREPARE MULTICLASS TARGET

def prepare_multiclass_target(df):
    labels = pd.to_numeric(df["label"],errors="coerce")

    attack_categories = (df["attack_cat"].astype("string").str.strip())

    # Normal records receive the Normal category
    attack_categories = attack_categories.copy()
    attack_categories.loc[labels == 0] = "Normal"

    # Empty or '-' attack categories are unknown for records labelled as attacks

    attack_categories = attack_categories.replace(["", "-"],pd.NA)

    # Valid multiclass records:
    # Normal records with label 0, Attack records with a known attack category

    valid_mask =((labels ==0) | ((labels == 1) & attack_categories.notna()))

    x, numeric_cols, categorical_cols = extract_features(df)

    x = x.loc[valid_mask]
    y = attack_categories.loc[valid_mask]
    y = y.astype(str)

    print("--- MULTICLASS TARGET INFORMATION ---")
    print("Valid records:",len(y))
    print("Excluded records:",(~valid_mask).sum())

    print("--- Attack category counts: ---")

    print(y.value_counts())

    return x, y, numeric_cols, categorical_cols
