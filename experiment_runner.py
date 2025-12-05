"""experiment_runner.py
Script to run rigorous few-shot experiments with varying k-shots.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from few_shot import FewShotClassifier

sns.set(style='whitegrid')

def load_data(csv_path, label_col=None):
    # Try reading with default separator (comma or auto-detect)
    df = pd.read_csv(csv_path, sep=None, engine='python')
    
    # If read as single column, try semicolon
    if df.shape[1] == 1:
        try:
            df_semi = pd.read_csv(csv_path, sep=';', engine='python')
            if df_semi.shape[1] > 1:
                df = df_semi
                print(f"  Detected semicolon separator. New shape: {df.shape}")
        except:
            pass

    if label_col is None:
        label_col = df.columns[-1]
    
    # Handle case where label_col is an index (int)
    if isinstance(label_col, int):
        label_col = df.columns[label_col]
        
    X = df.drop(columns=[label_col]).values
    y = df[label_col].values

    # Special handling for WineQuality: Map 1-10 (actually 3-9) to 0-2
    # 3,4,5 -> 0 (Low)
    # 6 -> 1 (Medium)
    # 7,8,9 -> 2 (High)
    if 'WineQuality' in os.path.basename(csv_path):
        print("  Applying WineQuality label transformation (3-5->0, 6->1, 7-9->2)")
        y_new = np.zeros_like(y)
        y_new[y <= 5] = 0
        y_new[y == 6] = 1
        y_new[y >= 7] = 2
        y = y_new

    return X, y, label_col

def run_experiments(X, y, k_shots, n_runs=10, output_dir='results/experiments'):
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    
    classes = np.unique(y)
    n_classes = len(classes)
    
    print(f"Starting experiments on {n_classes} classes.")
    print(f"K-shot values: {k_shots}")
    print(f"Runs per k: {n_runs}")
    
    for k in k_shots:
        print(f"\nRunning {k}-shot experiments...")
        for run in range(n_runs):
            # Create k-shot split
            # We need exactly k examples per class for training
            # StratifiedShuffleSplit doesn't guarantee exact k per class easily if classes are imbalanced or small
            # So we do manual sampling
            
            train_indices = []
            test_indices = []
            
            for cls in classes:
                cls_indices = np.where(y == cls)[0]
                if len(cls_indices) < k + 1:
                    print(f"Warning: Class {cls} has only {len(cls_indices)} samples, skipping run for k={k}")
                    continue
                
                # Randomly select k for training
                perm = np.random.permutation(cls_indices)
                train_indices.extend(perm[:k])
                test_indices.extend(perm[k:])
            
            test_indices = np.array(test_indices, dtype=int)
            train_indices = np.array(train_indices, dtype=int)
            
            if len(test_indices) == 0:
                continue
                
            X_test = X[test_indices]
            y_test = y[test_indices]

            if k == 0:
                # 0-shot case: Unsupervised clustering on the test set
                X_train = X_test
                y_train = None
                mode = '0-shot'
            else:
                if len(train_indices) == 0:
                    continue
                X_train = X[train_indices]
                y_train = y[train_indices]
                mode = 'few-shot'
            
            # Train classifier
            clf = FewShotClassifier(mode=mode, max_iters=30)
            clf.fit(X_train, y_train, classes=classes)
            
            # Predict
            y_pred = clf.predict(X_test)
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
            
            try:
                y_proba = clf.predict_proba(X_test)
                if n_classes == 2:
                    # For binary case, roc_auc_score expects shape (n_samples,) for positive class
                    # or (n_samples, 2). If (n_samples, 2), it might expect multi_class param.
                    # Let's use the positive class probability (column 1) if binary.
                    # But we need to be careful about class ordering. clf.classes_ is sorted.
                    # Assuming 0 and 1 labels, column 1 is prob of class 1.
                    if y_proba.shape[1] == 2:
                        auc = roc_auc_score(y_test, y_proba[:, 1])
                    else:
                        # Fallback if something weird happens with shape
                        auc = 0.0
                else:
                    auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
            except Exception as e:
                print(f"Warning: AUC calculation failed: {e}")
                auc = 0.0
            
            results.append({
                'k_shot': k,
                'run': run,
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1_macro': f1,
                'auc': auc,
                'n_train': len(X_train),
                'n_test': len(X_test)
            })
            
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(output_dir, 'experiment_results.csv'), index=False)
    
    # Aggregate results
    summary = results_df.groupby('k_shot').agg({
        'accuracy': ['mean', 'std', 'var'],
        'precision': ['mean', 'std', 'var'],
        'recall': ['mean', 'std', 'var'],
        'f1_macro': ['mean', 'std', 'var'],
        'auc': ['mean', 'std', 'var']
    }).reset_index()
    
    # Flatten columns
    summary.columns = ['_'.join(col).strip() if col[1] else col[0] for col in summary.columns.values]
    summary.to_csv(os.path.join(output_dir, 'experiment_summary.csv'), index=False)
    
    print("\nExperiments completed. Metrics Summary:")
    for _, row in summary.iterrows():
        print(f"k={int(row['k_shot'])}: Acc={row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}, AUC={row['auc_mean']:.3f} ± {row['auc_std']:.3f}")
    
    return results_df, summary

def plot_metrics(summary_df, output_dir='results/experiments', filename='metrics_vs_kshot.png'):
    plt.figure(figsize=(12, 8))
    
    k_shots = summary_df['k_shot']
    metrics = ['accuracy', 'precision', 'recall', 'f1_macro', 'auc']
    
    for metric in metrics:
        mean_col = f'{metric}_mean'
        std_col = f'{metric}_std'
        if mean_col in summary_df.columns:
            # Use .get for std_col in case it's missing, default to 0
            yerr = summary_df[std_col] if std_col in summary_df.columns else 0
            plt.errorbar(k_shots, summary_df[mean_col], yerr=yerr, 
                         fmt='-o', capsize=5, label=metric.capitalize().replace('_', ' '))
    
    plt.xlabel('K-Shot (Examples per class)')
    plt.ylabel('Score')
    plt.title('Few-Shot Classification Metrics vs K-Shot')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path)
    plt.close()
    print(f"Plot saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to CSV dataset')
    parser.add_argument('--label-col', default=None, help='Label column')
    parser.add_argument('--n-runs', type=int, default=10, help='Number of runs per k-shot')
    parser.add_argument('--k-shots', nargs='+', type=int, default=[1, 3, 5, 10], help='List of k-shot values')
    
    args = parser.parse_args()
    
    X, y, label_col = load_data(args.csv, args.label_col)
    print(f"Loaded data: {X.shape} samples, label='{label_col}'")
    
    results_df, summary_df = run_experiments(X, y, args.k_shots, args.n_runs)
    plot_metrics(summary_df)
