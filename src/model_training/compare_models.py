from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT/"reports"/"model_evaluation"

for task in ["binary", "multiclass"]:

    file_path = REPORT_DIR/task/"model_comparison.csv"

    df = pd.read_csv(file_path)
    print(f"\n{task.upper()} MODEL COMPARISON")
    print(df)

    # Compare macro F1 scores
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="model",
        y="f1_macro"
    )

    plt.title(f"{task.capitalize()} Classification - Macro F1")
    plt.xlabel("Model")
    plt.ylabel("Macro F1 Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()

    output_path = REPORT_DIR/task/"f1_comparison.png"

    plt.savefig(output_path)
    plt.show()
    print("Graph saved:", output_path)