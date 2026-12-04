
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "creditcard_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


def prepare_features(df):
    """Separate input features and target variable."""

    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' is missing.")

    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].copy()

    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y


def split_data(X, y):
    """Split data into stratified training and testing sets."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


def save_prepared_data(X_train, X_test, y_train, y_test):
    """Save unscaled training and testing datasets."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

    print("\nUnscaled feature datasets saved successfully!")


def prepare_data(df):
    """Execute feature preparation and train-test splitting."""

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    save_prepared_data(X_train, X_test, y_train, y_test)

    return X_train, X_test, y_train, y_test


def main():
    """Run feature preparation independently."""

    df = pd.read_csv(DATA_PATH)

    prepare_data(df)


if __name__ == "__main__":
    main()
