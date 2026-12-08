[README_credit_card_fraud_imbalanced.md](https://github.com/user-attachments/files/36031506/README_credit_card_fraud_imbalanced.md)
# Credit Card Fraud Detection on Highly Imbalanced Data

[![Open in Google
Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RAFNIZ/credit-card-fraud-imbalanced/blob/main/credit_card_fraud_imbalanced.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-yellow?logo=googlecolab&logoColor=white)

A reproducible machine-learning experiment comparing supervised
classification algorithms for credit card fraud detection under severe
class imbalance. This repository accompanies an academic research study
and provides a Google Colab notebook for data preparation, model
development, statistical comparison, imbalance-handling experiments, and
final evaluation.

> **Research focus:** evaluating fraud detection performance when
> fraudulent transactions represent only a very small fraction of the
> dataset. Precision--Recall AUC (PR-AUC) is treated as the primary
> evaluation metric because accuracy alone can be misleading under
> severe class imbalance.

------------------------------------------------------------------------

## Research Overview

The study evaluates four supervised classifiers and a majority-class
baseline:

  Model                       Role
  --------------------------- -------------------------
  K-Nearest Neighbors (KNN)   Supervised classifier
  Decision Tree               Supervised classifier
  Logistic Regression         Supervised classifier
  Gaussian Naive Bayes        Supervised classifier
  Dummy Classifier            Majority-class baseline

The experiments are organized into two tracks:

-   **Track A --- Model comparison:** hyperparameter tuning using
    `GridSearchCV`, followed by repeated stratified cross-validation and
    pairwise Wilcoxon signed-rank tests with Bonferroni correction.
-   **Track B --- Imbalance handling:** comparison of unmodified
    training data, class-weighted learning, and Synthetic Minority
    Over-sampling Technique (SMOTE) for Decision Tree, Gaussian Naive
    Bayes, and Logistic Regression.

The final model assessment uses a separate stratified hold-out test set.

## Dataset

The experiments use the **Credit Card Fraud Detection** dataset
published by the Machine Learning Group of Université Libre de Bruxelles
(ULB).

-   Original observations: **284,807 transactions**
-   Features: **30 numerical input features** (`Time`, `Amount`, and
    anonymized PCA components)
-   Target: `Class` (`0` = legitimate transaction; `1` = fraud)
-   Fraud cases in the cleaned data: **473**
-   Cleaned observations after duplicate removal: **283,726**
-   Fraud prevalence after cleaning: approximately **0.167%**

The notebook attempts to obtain `creditcard.csv` from the configured
dataset sources. The dataset is not stored in this repository.

**Dataset source:** [ULB Credit Card Fraud Detection dataset on
Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Experimental Methodology

### A. Data Splitting and Validation

The dataset is divided into 80% training data (226,980 transactions, including 378 fraud cases) and 20% test data (56,746 transactions, including 95 fraud cases) using stratified sampling with `random_state=42`. The test set is kept separate and used only for the final evaluation. Because K-Nearest Neighbors (KNN) requires substantial computation on large datasets, the comparison of the four classifiers and hyperparameter tuning are conducted on a stratified subsample of 100,000 training observations (including 167 fraud cases). Model comparison uses 5-fold stratified cross-validation repeated 3 times (15 scores per model). The effect of class-imbalance handling techniques is evaluated separately on the full training set using one run of 5-fold stratified cross-validation, excluding KNN.

### 1. Data preparation

-   Load and validate the dataset.
-   Check missing values and remove duplicate observations.
-   Separate input features from the binary target.
-   Apply a stratified 80:20 train--test split using `random_state=42`.
-   Keep the test set untouched during model selection and
    cross-validation.

### 2. Track A --- Model tuning and comparison

-   Use a stratified training subsample for hyperparameter tuning.
-   Optimize model configurations with five-fold `GridSearchCV` using
    average precision (PR-AUC) as the scoring metric.
-   Compare models using `RepeatedStratifiedKFold`.
-   Apply pairwise Wilcoxon signed-rank tests to fold-level PR-AUC
    scores.
-   Apply Bonferroni correction across six pairwise comparisons.

### 3. Track B --- Imbalance handling

For Decision Tree, Gaussian Naive Bayes, and Logistic Regression,
compare:

1.  Unmodified training data.
2.  Class-weighted learning (balanced class priors for Gaussian Naive
    Bayes).
3.  SMOTE applied within the training pipeline.

### 4. Final hold-out evaluation

The selected model configurations are refitted on the training data and
evaluated on the held-out test set. The test set is reserved for this
final assessment.

## Evaluation Metrics

The notebook reports:

  -----------------------------------------------------------------------
  Metric                              Purpose
  ----------------------------------- -----------------------------------
  Precision                           Proportion of predicted fraud cases
                                      that are actually fraud

  Recall                              Proportion of actual fraud cases
                                      detected

  F1-score                            Harmonic mean of precision and
                                      recall

  PR-AUC / Average Precision          Overall precision--recall ranking
                                      performance; primary metric

  Matthews Correlation Coefficient    Balanced measure of binary
  (MCC)                               classification quality

  Confusion Matrix                    Counts of true positives, true
                                      negatives, false positives, and
                                      false negatives

  Runtime                             Training and inference time
                                      measured during execution
  -----------------------------------------------------------------------

Accuracy is not used as the main selection metric because the target
classes are highly imbalanced.

## Reproducibility and Leakage Prevention

-   Random seed: `42`.
-   Stratified splitting preserves the class ratio across data
    partitions.
-   `StandardScaler` is placed inside the machine-learning pipeline.
-   SMOTE is also applied inside the pipeline, so resampling occurs only
    within each training fold.
-   Cross-validation and model selection use training data only.
-   The hold-out test set is used for final evaluation, not
    hyperparameter tuning.
-   Library versions and experiment outputs are recorded by the
    notebook.

**Statistical interpretation note:** repeated cross-validation folds
share overlapping training observations. Therefore, Wilcoxon test
p-values should be interpreted as indicative rather than as fully
independent-sample inference. The notebook also documents the
uncertainty associated with the small number of fraud cases in the
hold-out test set.

## Quick Start

### Run in Google Colab

1.  Open the notebook using the **Open in Google Colab** badge at the
    top of this page.
2.  Select **Runtime → Run all**.
3.  Follow the notebook prompts if dataset download or upload is
    required.
4.  Allow the notebook to complete all experiment stages.
5.  Review the generated tables, plots, and exported result files.

### Execution modes

The optimized notebook provides two execution configurations:

  -----------------------------------------------------------------------
  Configuration                       Intended use
  ----------------------------------- -----------------------------------
  `FAST_MODE = True`                  Quick pipeline check and
                                      exploratory execution with reduced
                                      sample sizes and fewer
                                      cross-validation folds

  `FAST_MODE = False`                 Full experimental configuration
                                      intended for the research workflow
  -----------------------------------------------------------------------

**Important:** results generated with `FAST_MODE=True` are exploratory.
They must not be presented as results from the full experimental
protocol. For final research reporting, set `FAST_MODE=False` and rerun
the notebook from the first cell. Record the selected mode alongside the
reported results.

## Repository Structure

``` text
credit-card-fraud-imbalanced/
├── credit_card_fraud_imbalanced.ipynb   # Main Google Colab experiment
├── README.md                            # Project and research documentation
└── .gitignore                           # Git ignore rules
```

During execution, the notebook generates result tables and
visualizations in its working environment, including:

-   Hyperparameter tuning results
-   Cross-validation summaries and fold-level scores
-   Wilcoxon test results
-   Imbalance-handling comparison
-   Hold-out evaluation metrics
-   Confusion matrices
-   Precision--Recall curves
-   Exported experiment artifacts

Generated outputs are not committed automatically; download or commit
them separately if they are needed for research archiving.

## Technologies

-   Python
-   Google Colab / Jupyter Notebook
-   NumPy and pandas
-   Matplotlib
-   scikit-learn
-   imbalanced-learn
-   SciPy

## Research Scope and Limitations

This repository is an experimental companion to an academic study, not a
production fraud-detection service. The dataset is anonymized and
historical; performance on this benchmark does not guarantee performance
on live transaction streams. The small number of fraud observations also
means that hold-out precision and recall can have substantial sampling
uncertainty.

## Citation

If you use this repository in academic work, cite the associated
research manuscript. Full bibliographic information and a DOI should be
added here when the manuscript is formally published.

## Author

**RAFNIZ**

GitHub: [@RAFNIZ](https://github.com/RAFNIZ)

------------------------------------------------------------------------

*This repository is maintained for research reproducibility and academic
documentation.*
