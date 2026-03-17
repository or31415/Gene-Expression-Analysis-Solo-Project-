import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------
# Paths and folders
# ---------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
data_path = os.path.join(project_dir, "data", "GSE15852_series_matrix.txt")
results_dir = os.path.join(project_dir, "results")

os.makedirs(results_dir, exist_ok=True)

print("Dataset path:", data_path)
print("File exists:", os.path.exists(data_path))


# ---------------------------
# Load dataset
# ---------------------------
data = pd.read_csv(data_path, sep="\t", comment="!")
data = data.set_index("ID_REF")

print("\nDataset loaded successfully")
print("Dataset shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())


# ---------------------------
# Dataset structure
# The uploaded GEO series matrix shows samples are paired:
# Normal, Tumor, Normal, Tumor, ...
# So even columns are normal and odd columns are tumor.
# ---------------------------
normal_samples = data.iloc[:, ::2]
tumor_samples = data.iloc[:, 1::2]

print("\nNormal samples shape:", normal_samples.shape)
print("Tumor samples shape:", tumor_samples.shape)

# Sanity check: both should have 43 columns
assert normal_samples.shape[1] == tumor_samples.shape[1], "Paired sample counts do not match."


# ---------------------------
# Differential expression on full dataset
# Because samples are paired by patient, use paired t-test.
# ---------------------------
normal_mean = normal_samples.mean(axis=1)
tumor_mean = tumor_samples.mean(axis=1)
fold_change = tumor_mean - normal_mean

p_values = []
for gene in data.index:
    _, p_val = ttest_rel(
        tumor_samples.loc[gene],
        normal_samples.loc[gene],
        nan_policy="omit"
    )
    p_values.append(p_val)

p_values = pd.Series(p_values, index=data.index).fillna(1.0)

top_n = 50
top_genes_full = p_values.nsmallest(top_n).index

print(f"\nTop {top_n} most significant genes (full dataset):")
print(top_genes_full.tolist())


# ---------------------------
# Heatmap of top genes
# ---------------------------
heatmap_data = data.loc[top_genes_full]

plt.figure(figsize=(14, 8))
sns.heatmap(heatmap_data, cmap="viridis")
plt.title("Heatmap of Top 50 Differentially Expressed Genes")
plt.xlabel("Samples")
plt.ylabel("Genes")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "heatmap_top_50_genes.png"), dpi=300)
plt.show()


# ---------------------------
# Volcano plot
# ---------------------------
p_threshold = 0.05
fc_threshold = 1.0

significant = (p_values < p_threshold) & (np.abs(fold_change) > fc_threshold)

plt.figure(figsize=(10, 6))

plt.scatter(
    fold_change[~significant],
    -np.log10(p_values[~significant]),
    alpha=0.3,
    label="Not significant"
)

plt.scatter(
    fold_change[significant],
    -np.log10(p_values[significant]),
    alpha=0.7,
    label="Significant"
)

# Label top 10 genes
top_10 = p_values.nsmallest(10).index
for gene in top_10:
    x = fold_change.loc[gene]
    y = -np.log10(p_values.loc[gene])
    plt.text(x, y, gene, fontsize=8)

plt.xlabel("Mean Difference (Tumor - Normal)")
plt.ylabel("-log10(p-value)")
plt.title("Volcano Plot of Paired Gene Expression Analysis")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "volcano_plot.png"), dpi=300)
plt.show()


# ---------------------------
# PCA plot
# Standardize samples before PCA
# ---------------------------
X_all = data.T  # rows = samples, columns = genes
scaler = StandardScaler()
X_all_scaled = scaler.fit_transform(X_all)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_all_scaled)

labels_full = np.array([0 if i % 2 == 0 else 1 for i in range(data.shape[1])])

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[labels_full == 0, 0], X_pca[labels_full == 0, 1], label="Normal")
plt.scatter(X_pca[labels_full == 1, 0], X_pca[labels_full == 1, 1], label="Tumor")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA of Breast Tissue Samples")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "pca_plot.png"), dpi=300)
plt.show()


# ---------------------------
# Machine Learning (pair-aware and leak-free)
#
# Since the dataset is paired by patient:
# Pair 0 = columns 0 and 1
# Pair 1 = columns 2 and 3
# ...
#
# Split by patient pairs, not individual samples.
# Then select top genes ONLY from training data.
# ---------------------------
num_pairs = normal_samples.shape[1]
pair_indices = np.arange(num_pairs)

train_pairs, test_pairs = train_test_split(
    pair_indices,
    test_size=0.2,
    random_state=42
)

# Build training columns: normal and tumor for each selected pair
train_cols = []
for pair_idx in train_pairs:
    train_cols.extend([2 * pair_idx, 2 * pair_idx + 1])

test_cols = []
for pair_idx in test_pairs:
    test_cols.extend([2 * pair_idx, 2 * pair_idx + 1])

train_data = data.iloc[:, train_cols]
test_data = data.iloc[:, test_cols]

# Separate normal and tumor within training set
train_normal = train_data.iloc[:, ::2]
train_tumor = train_data.iloc[:, 1::2]

# Paired t-test on training data only for feature selection
train_p_values = []
for gene in data.index:
    _, p_val = ttest_rel(
        train_tumor.loc[gene],
        train_normal.loc[gene],
        nan_policy="omit"
    )
    train_p_values.append(p_val)

train_p_values = pd.Series(train_p_values, index=data.index).fillna(1.0)

top_n_ml = 50
top_genes_ml = train_p_values.nsmallest(top_n_ml).index

print(f"\nTop {top_n_ml} genes selected for ML from training data only:")
print(top_genes_ml.tolist())

# Create ML feature matrices
X_train = train_data.loc[top_genes_ml].T
X_test = test_data.loc[top_genes_ml].T

# Labels alternate Normal/Tumor within each pair
y_train = np.array([0 if i % 2 == 0 else 1 for i in range(X_train.shape[0])])
y_test = np.array([0 if i % 2 == 0 else 1 for i in range(X_test.shape[0])])

# Standardize based on training data only
scaler_ml = StandardScaler()
X_train_scaled = scaler_ml.fit_transform(X_train)
X_test_scaled = scaler_ml.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\nMachine Learning Results")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Tumor"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ---------------------------
# Save top genes table
# ---------------------------
results_table = pd.DataFrame({
    "fold_change_tumor_minus_normal": fold_change,
    "p_value": p_values
}).sort_values("p_value")

results_table.to_csv(os.path.join(results_dir, "differential_expression_results.csv"))

print("\nSaved files to results folder:")
print("- heatmap_top_50_genes.png")
print("- volcano_plot.png")
print("- pca_plot.png")
print("- differential_expression_results.csv")