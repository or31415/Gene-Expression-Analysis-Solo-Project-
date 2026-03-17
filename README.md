Breast Cancer Gene Expression Analysis & Classification
Overview

This project analyzes breast cancer gene expression data to identify genes associated with tumor tissue and build a machine learning model to classify samples as normal or tumor.

The dataset contains paired normal and tumor breast tissue samples from 43 patients, resulting in 86 gene expression profiles across approximately 22,000 genes. The analysis pipeline performs statistical testing, visualization, dimensionality reduction, and classification.

This project was independently developed as part of a personal exploration of bioinformatics and data science applications in healthcare.

Dataset

The data used in this project comes from the NCBI Gene Expression Omnibus (GEO).

Dataset: GSE15852
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE15852

The dataset contains:

43 breast tumor samples and 43 paired normal breast tissue samples

~22,000 gene expression measurements per sample

Each tumor sample is paired with a normal sample from the same patient.

Project Goals

The objectives of this project were to:

Explore gene expression differences between tumor and normal tissue. Identify statistically significant genes associated with cancer. Visualize gene expression patterns. Train a machine learning model to classify tumor vs. normal samples.

Methods: Data processing, loaded GEO microarray data using Python, and structured data with genes as rows and samples as columns.

Identified paired samples (normal and tumor) for each patient

Differential Expression Analysis

A paired t-test was used to compare tumor and normal expression levels for each gene across patients. This approach accounts for the matched study design.

The top 50 most significant genes were selected based on p-values.

Visualization

Several visualization techniques were used to explore the dataset:

Heatmap

Displays expression levels for the top differentially expressed genes across samples.

Volcano Plot

Shows gene expression differences (tumor vs normal) and statistical significance.

Genes with large expression differences and strong statistical significance appear in the upper corners of the plot.

PCA (Principal Component Analysis)

Dimensionality reduction was used to visualize whether tumor and normal samples form separate clusters in gene expression space.

Machine Learning Model

A Random Forest classifier was trained to distinguish tumor from normal tissue samples.

Feature Selection

To avoid data leakage, gene selection was performed only on the training data. The top 50 statistically significant genes were used as model features.

Model Evaluation

The dataset was split by patient pairs into training and testing sets.

Final model performance:

Accuracy: 77.8%
Test samples: 18

Confusion Matrix:
Predicted
        Normal   Tumor
Actual
Normal     8        1
Tumor      3        6

Technologies Used:

Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
SciPy

Example Visualizations

The analysis generates several plots saved in the results folder:
Heatmap of significant genes
Volcano plot of gene expression differences
PCA visualization of sample clustering

These plots help reveal patterns in gene expression between normal and tumor tissue.

Key Takeaways

Gene expression patterns can distinguish tumor tissue from normal tissue. Paired statistical testing improves the validity of differential expression analysis. Machine learning models can classify tissue type using a small subset of significant genes.

Author
Olivia Rosenberger

Computer Science student pursuing a Biology minor and Undergraduate Certificate in Cybersecurity with interests in data science, cybersecurity, and bioinformatics applications in healthcare.