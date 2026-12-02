from pathlib import Path
import pandas as pd
import numpy as np
import json

#step 1: define project paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "datasets" / "UNSW-NB15" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


#Step 2: define dataset files


FILES = {
    "Training": RAW_DIR / "UNSW_NB15_training-set.csv",
    "Testing": RAW_DIR / "UNSW_NB15_testing-set.csv"
}

#Step 3: method to inspect dataset


def inspect_dataset(name, file_path):
    print("=" * 60)
    print()
    print(f"{name.upper()} DATASET INSPECTION")
    print("=" * 60)
    print()
    
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return None

    df = pd.read_csv(file_path, low_memory=False)
    
    print("1. BASIC INFORMATION")
    print("Dataset shape:", df.shape)
    print("Total rows:", df.shape[0])
    print("Total columns:", df.shape[1])

    print("Column names:")
    print(df.columns.tolist())
    print("First five records:")
    print(df.head())
    print("Dataset information:")
    df.info()
    print("=" * 60)
    print()
    
    print("2. DATA TYPES")

    print(df.dtypes)

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    categorical_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

    print("Numerical columns:", len(numeric_columns))
    print("Categorical columns:", len(categorical_columns))
    print("=" * 60)
    print()
    
    print("3. ACTUAL MISSING VALUES (NaN)")
    missing_values = df.isnull().sum()
    
    missing_values = missing_values[missing_values > 0].sort_values(ascending=False)

    if missing_values.empty:
        print("No missing values found.")
    else:
        print(missing_values)
    print("=" * 60)
    print()
    
    print("4. EMPTY OR WHITESPACE VALUES")
    empty_counts = {}
    for col in categorical_columns:
        count = (df[col].astype("string").str.strip().eq("").sum())
        
        if count > 0:
            empty_counts[col] = int(count)
    
    if empty_counts:
        print(pd.Series(empty_counts))
    else:
        print("No empty strings found.")
    pd.Series(empty_counts, name = "empty_count").to_csv(REPORT_DIR / f"{name.lower()}_empty_values.csv")
    
    print("=" * 60)
    print()

    #  SPECIAL DASH VALUES
    print("5. SPECIAL '-' VALUES")

    dash_counts = {}
    for col in categorical_columns:
        count = (df[col].astype("string").str.strip().eq("-").sum())

        if count > 0:
            dash_counts[col] = int(count)

    if dash_counts:
        print(pd.Series(dash_counts))
    else:
        print("No '-' values found.")

    pd.Series(dash_counts,name="dash_count").to_csv(
        REPORT_DIR / f"{name.lower()}_dash_values.csv"
    )  
    print("=" * 60)
    print()
    
    # 6. INFINITE VALUES
    print("6. INFINITE NUMERICAL VALUES")

    numeric_df = df.select_dtypes(include=np.number)

    infinite_counts = pd.Series(np.isinf(numeric_df).sum())
    infinite_counts = infinite_counts[infinite_counts > 0]

    if infinite_counts.empty:
        print("No infinite values found.")
    else:
        print(infinite_counts)

    infinite_total = int(np.isinf(numeric_df).sum().sum())

    infinite_counts.to_csv(
        REPORT_DIR / f"{name.lower()}_infinite_values.csv"
    )
    print("=" * 60)
    print()
    

    # 7. ZERO VALUES
    print("7. ZERO VALUES")

    zero_counts = (numeric_df == 0).sum()

    zero_counts = zero_counts[zero_counts>0].sort_values(ascending=False)

    if zero_counts.empty:
        print("No zero values found.")
    else:
        print(zero_counts)

    zero_counts.to_csv(REPORT_DIR / f"{name.lower()}_zero_values.csv")
    print("=" * 60)
    print()
    
    print("8. DUPLICATE RECORDS")
    duplicate_count = df.duplicated().sum()
    print("Total duplicate records:", duplicate_count)
    print("=" * 60)
    print()
    
    print("9. BINARY CLASS DISTRIBUTION")
    if "label" in df.columns:
        binary_count = df["label"].value_counts(dropna=False)
        
        print(binary_count)
        
        print("Binary class percentages: ")
        print(
            df["label"].value_counts(normalize=True,dropna=False) * 100
        )
    else:
        binary_count = None
        print("'label' column not found")
    print("=" * 60)
    print()
    
    
    print("10. ATTACK CATEGORY DISTRIBUTION")

    if "attack_cat" in df.columns:
        attack_counts = df["attack_cat"].value_counts(dropna=False)

        print(attack_counts)

        print("Attack category percentages:")
        print(df["attack_cat"].value_counts(normalize=True,dropna=False) * 100)

    else:
        attack_counts = None
        print("'attack_cat' column not found.")
        
    print("=" * 60)
    print()
    
    # LABEL AND ATTACK CATEGORY RELATIONSHIP

    print("11. LABEL VS ATTACK CATEGORY")

    if "label" in df.columns and "attack_cat" in df.columns:

        label_attack = pd.crosstab(df["label"],df["attack_cat"],dropna=False)

        print(label_attack)

        label_attack.to_csv( REPORT_DIR / f"{name.lower()}_label_attack_relationship.csv")
    print("=" * 60)
    print()

   
    #UNIQUE CATEGORICAL VALUES

    print("12. UNIQUE CATEGORICAL VALUES")

    unique_values = {}

    for col in categorical_columns:

        unique_values[col] = [str(value) for value in df[col].dropna().unique()]

        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).head(20))

    with open(
        REPORT_DIR / f"{name.lower()}_categorical_values.json", "w"
    ) as file:

        json.dump(
            unique_values,
            file,
            indent=4
        )
    print("=" * 60)
    print()   
        
    print("13. NUMERICAL STATISTICS")
    print(df.describe().T)
    print("=" * 60)
    print()
    
    print("14. SAVED INDIVIDUAL REPORTS")
    missing_values.to_csv(REPORT_DIR / f"{name.lower()}_missing_values.csv")

    df.describe(include="all").T.to_csv(REPORT_DIR / f"{name.lower()}_summary.csv")

    if "label" in df.columns:
        df["label"].value_counts(dropna=False).to_csv(
            REPORT_DIR / f"{name.lower()}_binary_distribution.csv"
        )

    if "attack_cat" in df.columns:
        df["attack_cat"].value_counts(dropna=False).to_csv(
            REPORT_DIR / f"{name.lower()}_attack_distribution.csv"
        )
        
    #Returning inspected statistics
    statistics = {
        "dataset": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isnull().sum().sum()),
        "empty_cells": int(sum(empty_counts.values())),
        "dash_cells": int(sum(dash_counts.values())),
        "infinite_values": infinite_total,
        "duplicate_rows": int(duplicate_count),
        "zero_values": int(zero_counts.sum()),
        "numerical_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns)
    }
    return statistics

#Step 4: inspecting both datasets
def main():
    all_statistics = []
    
    for name, file_path in FILES.items():
        result = inspect_dataset(name, file_path)
        if result is not None:
            all_statistics.append(result)
    
    #step 5: save final inspection report
    
    if all_statistics:
        report = pd.DataFrame(all_statistics)
        
        print("=" * 60)
        print("FINAL DATASET COMPARISON")
        print("=" * 60)
        
        print(report.to_string(index=False))
        report.to_csv(
            REPORT_DIR / "unsw_inspection_report.csv",
            index=False
        )
        
        with open(REPORT_DIR / "unsw_inspection_report.json","w") as file:
            json.dump(
                all_statistics,
                file,
                indent=4
            )
            
            
        print("Inspection completed successfully!")
        print("Reports saved inside:", REPORT_DIR)


if __name__ == "__main__":
    main()