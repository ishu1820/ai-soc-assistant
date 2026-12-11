from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT/"datasets"/"UNSW-NB15"/"processed"
REPORT_DIR = (PROJECT_ROOT/"reports"/"model_improvement"/"class_distribution")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

def analyze_task(task):

    print("=" * 80)
    print("CLASS DISTRIBUTION:", task.upper())
    print("=" * 80)

    y_path = DATA_DIR/task/"y_train.csv"

    df = pd.read_csv(y_path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if "target" in df.columns:
        labels = df["target"]
    else:
        labels = df.iloc[:, 0]

    counts = labels.value_counts().sort_values(ascending=False)

    percentages = (labels.value_counts(normalize=True) * 100).reindex(counts.index)

    distribution = pd.DataFrame({"Class": counts.index,"Count": counts.values,"Percentage": percentages.values})
    print(distribution.to_string(index=False))

    distribution.to_csv(REPORT_DIR / f"{task}_class_distribution.csv", index=False)

    plt.figure(figsize=(10, 6))

    sns.barplot(data=distribution, x="Class", y="Count")

    plt.title(f"{task.capitalize()} Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(REPORT_DIR / f"{task}_distribution.png")
    plt.show()



if __name__ == "__main__":
    analyze_task("binary")
    analyze_task("multiclass")