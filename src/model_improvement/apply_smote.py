
from pathlib import Path
import pandas as pd
from scipy.sparse import load_npz, save_npz
from imblearn.over_sampling import RandomOverSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT/"datasets"/"UNSW-NB15"/"processed"

OUTPUT_DIR = (PROJECT_ROOT/"datasets"/"UNSW-NB15"/"processed"/"resampled")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_labels(path):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    if "target" in df.columns:
        return df["target"]

    return df.iloc[:, 0]


def resample_task(task):

    print("=" * 80)
    print("RESAMPLING:", task.upper())
    print("=" * 80)

    input_folder = DATA_DIR/task
    output_folder = OUTPUT_DIR/task

    output_folder.mkdir(parents=True, exist_ok=True)

    # Load training data only
    x_train = load_npz(input_folder/"x_train.npz")
    y_train = load_labels(input_folder/"y_train.csv")

    print("Before resampling:")
    print(y_train.value_counts())

    # Random oversampling duplicates minority samples.
    sampler = RandomOverSampler(random_state=42)

    x_resampled, y_resampled = sampler.fit_resample(x_train,y_train)

    print("=" * 80)
    print("After resampling:")
    print(pd.Series(y_resampled).value_counts())

    # Save resampled training data
    save_npz(output_folder/"x_train_resampled.npz", x_resampled)

    pd.DataFrame({
        "target": y_resampled
    }).to_csv( output_folder/"y_train_resampled.csv",index=False)
    
    print("=" * 80)
    print("Resampled data saved:", output_folder)


if __name__ == "__main__":
    resample_task("binary")
    resample_task("multiclass")
