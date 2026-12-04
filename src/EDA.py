import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "creditcard.csv"
df = pd.read_csv(DATA_PATH)

def inspect_dataset(df):
    print("\n--- DATASET SHAPE ---")
    print(df.shape)

    print("\n--- FIRST 5 ROWS ---")
    print(df.head())

    print("\n--- COLUMN NAMES ---")
    print(df.columns.tolist())

    print("\n--- DATASET INFORMATION ---")
    df.info()

    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum().sum())

    print("\n--- DUPLICATE RECORDS ---")
    print(df.duplicated().sum())

    print("\n--- CLASS DISTRIBUTION ---")
    print(df["Class"].value_counts())

    print("\n--- CLASS DISTRIBUTION IN PERCENTAGE ---")
    print(df["Class"].value_counts(normalize=True) * 100)

    # Duplicate analysis
    duplicates = df[df.duplicated(keep=False)]

    print("\n--- DUPLICATE ANALYSIS ---")
    print("Total duplicate rows:", df.duplicated().sum())

    print("\nDuplicate records by class:")
    print(duplicates["Class"].value_counts())

    print("\nFraud distribution before removing duplicates:")
    print(df["Class"].value_counts())


sns.set_style("whitegrid")

# 1. Fraud vs Legitimate Transactions
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig("reports/class_distribution.png")
plt.show()

# 2. Transaction Amount Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Amount"], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.savefig("reports/amount_distribution.png")
plt.show()

# 3. Transaction Amount by Class
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount")
plt.title("Transaction Amount by Class")
plt.xlabel("Transaction Class")
plt.ylabel("Amount")
plt.savefig("reports/amount_by_class.png")
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(14, 10))
correlation = df.corr()
sns.heatmap(correlation, cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.savefig("reports/correlation_heatmap.png")
plt.show()

print("EDA completed successfully!")

