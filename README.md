# Few-Shot Classification with Fuzzy Binomial MAD

This project implements a **Few-Shot Classifier** using a novel **Fuzzy Binomial Mean Absolute Deviation (MAD)** approach. It is designed to classify data with very few training examples (k-shots) per class, leveraging fuzzy logic aggregation operators (GAD, HAD) to determine class membership.

## Table of Contents
- [Overview](#overview)
- [Dependencies](#dependencies)
- [Core Module: `few_shot.py`](#core-module-few_shotpy)
    - [Algorithm Logic](#algorithm-logic)
    - [Usage](#usage)
- [Running Experiments](#running-experiments)
    - [Single Dataset (`experiment_runner.py`)](#single-dataset-experiment_runnerpy)
    - [Batch Experiments (`run_all_experiments.py`)](#batch-experiments-run_all_experimentspy)
- [Jupyter Notebook](#jupyter-notebook)

## Overview

The core idea is to model each class not just by a centroid, but by a "fuzzy" similarity measure that accounts for the distribution of data.
- **0-Shot**: If no labels are provided, it defaults to KMeans clustering.
- **Few-Shot**: With labeled examples, it updates centroids and calculates adequacy degrees to classify new instances.

## Dependencies

The project requires Python 3 and the following libraries:
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`

You can install them via pip:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## References

The `references/` folder contains the foundational academic articles that describe the theoretical framework for this project:

1.  **"A New Approach for Classification of Multi-Class Problems with Few-Shot Learning"**: Describes the core Few-Shot logic and the use of fuzzy aggregation operators (GAD, HAD).
2.  **"Fuzzy Binomial MAD"**: Details the specific mathematical formulation of the Mean Absolute Deviation used in this implementation.

These papers are essential for understanding the mathematical derivation of the formulas used in `few_shot.py`.

## Core Module: `few_shot.py`

This is the main script containing the `FewShotClassifier` class and the mathematical logic.

### Algorithm Logic

The classification process involves several hierarchical steps of fuzzy aggregation:

1.  **Fuzzy Binomial MAD (Mean Absolute Deviation)**:
    Calculates the similarity between a data point vector $x$ and a class centroid $\rho$.
    $$ \text{MAD}(x, \rho) = \rho^x (1-\rho)^{1-x} $$
    *Note: Inputs are scaled to [0, 1] using MinMaxScaler to ensure validity.*

2.  **GAD (General Adequacy Degree)**:
    Aggregates the MAD values of a set of examples with respect to a centroid. It uses a combination of **T-norm** (AND-like) and **S-norm** (OR-like) logic to provide a robust measure of fit.

3.  **MGAD (Mean GAD)**:
    The average GAD score between classes (inter-class similarity) or within a class (intra-class similarity).

4.  **HAD (Higher Adequacy Degree)**:
    A higher-level score that combines the specific GAD of an instance with the global MGAD structure of the classes.
    $$ \text{HAD}_{k} = \sum_{p} \text{AD\_GAD}(\text{MGAD}_{k,p}, \text{GAD}_{p,x}) $$

5.  **Classification Rule**:
    The class with the highest HAD score is selected, provided it meets certain consistency checks (comparing instance GAD against the class's "Non-Inclusive" GAD).

### Usage

You can run `few_shot.py` directly to train and test on a single CSV file.

```bash
python few_shot.py --csv <path_to_csv> [options]
```

**Arguments:**
- `--csv`: Path to the dataset CSV file (Required).
- `--label-col`: Name or index of the label column. If omitted, defaults to the last column.
- `--mode`: `few-shot` (default) or `0-shot`.
- `--max-iters`: Maximum training iterations (default: 30).
- `--pre-scaled`: Flag to indicate if data is already scaled (skips internal scaling).

**Example:**
```bash
python few_shot.py --csv datasets/Iris.csv --mode few-shot
```

This will:
1.  Load the data.
2.  Train the `FewShotClassifier`.
3.  Generate plots in the `results/` directory (Error curve, PCA visualization, Confusion Matrix).
4.  Print classification metrics to the console.

---

## Running Experiments

### Single Dataset: `experiment_runner.py`

Use this script to perform a rigorous evaluation on a specific dataset with multiple "k-shot" scenarios (e.g., 1-shot, 3-shot, 5-shot). It performs multiple random runs for each k to ensure statistical significance.

```bash
python experiment_runner.py --csv <path_to_csv> [options]
```

**Arguments:**
- `--csv`: Path to CSV (Required).
- `--k-shots`: List of k values to test (default: 1 3 5 10).
- `--n-runs`: Number of random runs per k-shot (default: 10).

**Output:**
- Saves detailed results to `results/experiments/experiment_results.csv`.
- Saves a summary CSV and a plot of metrics vs. k-shot.

### Batch Experiments: `run_all_experiments.py`

This is the master script to run experiments on **all** CSV files found in the `datasets/` directory.

```bash
python run_all_experiments.py
```

**Functionality:**
1.  Scans `datasets/` for `.csv` files.
2.  For each dataset, calls `experiment_runner` logic.
3.  Aggregates results across all datasets.
4.  Generates a comprehensive **HTML Viewer** (`results/comprehensive_experiments/results_viewer.html`) containing:
    - Comparison tables for Accuracy, AUC, Precision, Recall, and F1.
    - Interactive charts.
    - Individual dataset breakdowns.

**Configuration:**
You can modify the `k_shots` list directly in the `run_all()` function in this file if you want to change the default experimental setup (currently set to `[1, 3, 5, 10]`).

---

## Jupyter Notebook

`few_shot_new.ipynb` is a Jupyter Notebook version of the `few_shot.py` logic. It is useful for:
- Interactive debugging.
- Step-by-step visualization.
- Educational purposes to understand the flow of the algorithm.

It has been updated to match the latest logic (Fuzzy Binomial MAD, MinMaxScaler) present in the Python scripts.
