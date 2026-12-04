
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "creditcard_cleaned.csv"


def load_data(file_path=DATA_PATH):
    """Load the original credit card dataset."""
    df = pd.read_csv(file_path)

    print("Original dataset shape:", df.shape)

    return df


def clean_data(df):
    """Remove duplicate records and validate the dataset."""

    print("\nRemoving duplicate records...")

    df = df.drop_duplicates().copy()

    print("Shape after removing duplicates:", df.shape)

    # Check missing values
    missing_values = df.isnull().sum().sum()
    print("Missing values:", missing_values)

    # Check remaining duplicates
    print("Remaining duplicates:", df.duplicated().sum())

    # Validate target column
    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' is missing.")

    # Display class distribution
    print("\nClass distribution:")
    print(df["Class"].value_counts())

    print("\nClass distribution percentage:")
    print(df["Class"].value_counts(normalize=True) * 100)

    return df


def save_cleaned_data(df, output_path=OUTPUT_PATH):
    """Save the cleaned dataset."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("\nCleaned dataset saved at:", output_path)


def preprocess_data():
    """Execute the complete data preprocessing stage."""

    df = load_data()
    df = clean_data(df)
    save_cleaned_data(df)

    return df


# Run independently when needed
if __name__ == "__main__":
    preprocess_data()
