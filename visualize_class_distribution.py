import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from imblearn.over_sampling import SMOTE

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------
# GRAPH 1: ORIGINAL DATASET DISTRIBUTION
# -------------------------------------------------

df = pd.read_csv(DATA_DIR / "creditcard_cleaned.csv")

class_counts = df["Class"].value_counts().sort_index()
class_names = ["Legitimate", "Fraudulent"]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(class_names, [class_counts[0], class_counts[1]])

ax.set_yscale("log")
ax.set_title("Original Dataset Class Distribution")
ax.set_xlabel("Transaction Class")
ax.set_ylabel("Number of Transactions (Log Scale)")

for bar, count in zip(bars, class_counts):
    percentage = count / len(df) * 100
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() * 1.15,
        f"{count:,}\n({percentage:.3f}%)",
        ha="center",
        fontsize=10,
    )

plt.tight_layout()
plt.savefig(REPORT_DIR / "original_class_distribution.png", dpi=300)
plt.close()


# -------------------------------------------------
# GRAPH 2: SMOTE-RESAMPLED TRAINING DISTRIBUTION
# -------------------------------------------------

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train_df = pd.read_csv(DATA_DIR / "y_train.csv")

if "Class" in y_train_df.columns:
    y_train = y_train_df["Class"]
else:
    y_train = y_train_df.iloc[:, 0]

y_train = y_train.astype(int)

# Apply SMOTE only to training data
smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

before_counts = y_train.value_counts().sort_index()
after_counts = pd.Series(y_resampled).value_counts().sort_index()

# Create comparison chart
fig, ax = plt.subplots(figsize=(11, 6))

x = [0, 1]
width = 0.35

before_bars = ax.bar(
    [i - width / 2 for i in x], before_counts.values, width, label="Before SMOTE"
)

after_bars = ax.bar(
    [i + width / 2 for i in x], after_counts.values, width, label="After SMOTE"
)

# Logarithmic scale makes the small fraud bar visible
ax.set_yscale("log")

ax.set_xticks(x)
ax.set_xticklabels(["Legitimate", "Fraudulent"])

ax.set_title("Training Class Distribution Before and After SMOTE", fontsize=15, pad=35)

ax.set_xlabel("Transaction Class", fontsize=12)
ax.set_ylabel("Number of Transactions (Log Scale)", fontsize=12)

# Place legend above the chart, outside the plotting area
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)

# Add count labels to all bars
for bars in [before_bars, after_bars]:
    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{int(height):,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

# Highlight the original minority-class count
fraud_bar = before_bars[1]

ax.annotate(
    "Only 378 fraud cases\nbefore SMOTE",
    xy=(fraud_bar.get_x() + fraud_bar.get_width() / 2, fraud_bar.get_height()),
    xytext=(35, 35),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", linewidth=1.3),
    fontsize=10,
    ha="left",
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray"),
)

ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(REPORT_DIR / "smote_class_distribution.png", dpi=300, bbox_inches="tight")

plt.close()

print("Both class distribution graphs saved successfully!")
print("Training before SMOTE:", before_counts.to_dict())
print("Training after SMOTE:", after_counts.to_dict())
