
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = (PROJECT_ROOT/"reports"/"model_evaluation")
IMPROVED_DIR = (PROJECT_ROOT/"reports"/"model_improvement"/"tuning")
OUTPUT_DIR = (PROJECT_ROOT/"reports"/"model_improvement")

for task in ["binary", "multiclass"]:

    baseline = pd.read_csv(
        BASELINE_DIR / task / "model_comparison.csv"
    )

    improved = pd.read_csv(
        IMPROVED_DIR / f"{task}_tuned_results.csv"
    )

    baseline_results = baseline[
        ["model", "f1_macro"]
    ].copy()

    baseline_results.columns = [
        "Model", "Validation Macro F1"
    ]

    improved_results = pd.DataFrame({
        "Model": ["RandomForest_Tuned"],
        "Validation Macro F1": [
            improved.iloc[0]["validation_f1_macro"]
        ]
    })

    comparison = pd.concat(
        [baseline_results, improved_results],
        ignore_index=True
    )

    print(f"\n{task.upper()} COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(OUTPUT_DIR / f"{task}_improvement_comparison.csv",index=False)

    plt.figure(figsize=(10, 5))

    plt.bar(
        comparison["Model"],
        comparison["Validation Macro F1"]
    )

    plt.title(f"{task.capitalize()} - Model Improvement")
    plt.xlabel("Model")
    plt.ylabel("Validation Macro F1")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / f"{task}_improvement_comparison.png")

    plt.show()