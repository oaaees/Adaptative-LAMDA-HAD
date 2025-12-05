"""few_shot.py
Implementación razonable del "Macro algoritmo Few shoot" descrito por el usuario.

Supuestos (detallados en README):
- MAD = mean absolute deviation entre vector y centroide
- GAD(k) = media de MADs de los ejemplos de la clase k respecto a su centroide
- MGAD = media de GADs sobre clases
- GAD_NIC(k) = GAD(k) / (MGAD + eps) (normalizado)
- Índice de asignación para una clase k: score = exp(-MAD(x, centroid_k) / (GAD_NIC(k)+eps))
  Si el max score supera un umbral, asignar esa clase; de lo contrario, si estamos en 0-shot usamos clustering.
- Actualización incremental de centroides con learning rate alpha cuando hay ejemplos etiquetados.

Este script soporta dos modos:
- 0-shot: no hay etiquetas de entrenamiento (aplica KMeans con k dado)
- few-shot: hay al menos un ejemplo por clase; actualiza centroides iterativamente hasta error_entrenamiento < threshold

Salida: métricas y gráficas (guardadas en `results/`)

Uso: python few_shot.py --csv PATH --label-col LABEL_COL (opcional) --mode few-shot
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.base import BaseEstimator, ClassifierMixin

sns.set(style='whitegrid')

def compute_mad(x, centroid, sigma=None):
    """
    Fuzzy Binomial MAD: rho^x * (1-rho)^(1-x)
    where rho = centroid.
    Assumes x and centroid are in [0, 1] (via MinMaxScaler).
    """
    x = np.array(x)
    
    # Clip x to [0, 1] to ensure exponents are non-negative
    # This handles cases where test data falls outside training range
    x = np.clip(x, 0.0, 1.0)
    
    # Clip centroid to avoid 0.0 or 1.0 bases, which can cause issues
    # even with non-negative exponents in some edge cases, or just for stability.
    eps = 1e-9
    centroid = np.clip(centroid, eps, 1.0 - eps)
    
    # Formula: rho^x * (1-rho)^(1-x)
    term1 = np.power(centroid, x)
    term2 = np.power(1 - centroid, 1 - x)
    return term1 * term2


def compute_gad(X_class, centroid, sigma, alfa=0.9):
    """
    GAD: mean MAD for examples in class to centroid.
    Uses T-norm and S-norm logic.
    Vectorized implementation.
    """
    if len(X_class) == 0:
        return 0.0
    
    # Vectorized compute_mad: returns (N, D) matrix of MAD values
    mads_matrix = compute_mad(X_class, centroid, sigma)
    
    # Flatten to find global max/min across all dimensions and examples
    all_mads = mads_matrix.flatten()
    
    # NEW CODE (Standard Summation of Ratios)
    # Avoid 0/1 division errors
    all_mads = np.clip(all_mads, 0.0001, 0.9999)
    
    # Calculate Sum of Ratios for T-norm (AND)
    # Sum of (1-x)/x
    sum_ratio_t = np.sum((1 - all_mads) / all_mads)
    term_t = 1 / (1 + sum_ratio_t)
    
    # Calculate Sum of Ratios for S-norm (OR)
    # Sum of x/(1-x)
    sum_ratio_s = np.sum(all_mads / (1 - all_mads))
    term_s = 1 - (1 / (1 + sum_ratio_s))
    
    # GAD Final
    gad = (alfa * term_t) + ((1 - alfa) * term_s)
    return float(gad)


def compute_mgad(X_class, centroid, sigma, alfa=0.9):
    """
    Calculate MGAD_{k,p}: Average GAD of individuals in X_class to centroid.
    """
    if len(X_class) == 0:
        return 0.0
    # Optimization: compute_gad for single instance
    gads_pt = [compute_gad([x], centroid, sigma, alfa=alfa) for x in X_class]
    return float(np.mean(gads_pt))


def compute_ad_gad(mgad_kp, gad_p_x):
    """
    Calculate AD_GAD_{k,p,X}
    """
    # Clamp bases to [0, 1] just in case
    base1 = np.clip(mgad_kp, 0.0, 1.0)
    base2 = np.clip(1.0 - mgad_kp, 0.0, 1.0)
    
    exp1 = gad_p_x
    exp2 = 1.0 - gad_p_x
    
    term1 = np.power(base1, exp1)
    term2 = np.power(base2, exp2)
    
    return term1 * term2


def compute_had(mgad_k_dict, gad_x_dict):
    """
    Calculate HAD_{k,X} = Sum(AD_GAD_{k,p,X}) over all p
    """
    had = 0.0
    for p, mgad_kp in mgad_k_dict.items():
        gad_px = gad_x_dict.get(p, 0.0)
        had += compute_ad_gad(mgad_kp, gad_px)
    return float(had)

def update_stats(centroid, m2, example, n_k):
    """
    Update centroid and M2 (sum of squares of differences) using Welford's algorithm.
    n_k is the count BEFORE update.
    """
    if centroid is None:
        return example, np.zeros_like(example)
    
    n_new = n_k + 1
    delta = example - centroid
    new_centroid = centroid + delta / n_new
    delta2 = example - new_centroid
    new_m2 = m2 + delta * delta2
    
    return new_centroid, new_m2


class FewShotClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, mode='few-shot', max_iters=50, tol=1e-4,
                 pre_scaled=False, random_state=None):
        self.mode = mode
        self.max_iters = max_iters
        self.tol = tol
        self.pre_scaled = pre_scaled
        self.random_state = random_state
        
        # State
        self.centroids_ = {}
        self.std_devs_ = {}
        self.m2_ = {} # Store M2 for online variance update
        self.gad_ = {}
        self.gad_nic_ = {}
        self.mgad_kp_ = {} # Store MGAD_{k,p} matrix
        self.counts_ = {}
        self.scaler_ = None
        self.classes_ = None
        self.history_ = []

    def fit(self, X, y=None, classes=None):
        """
        Fit the model.
        X: array-like of shape (n_samples, n_features)
        y: array-like of shape (n_samples,) or None
        classes: list of expected classes (optional)
        """
        # Standardize
        if self.pre_scaled:
            self.scaler_ = None
            Xs = X
        else:
            self.scaler_ = MinMaxScaler()
            Xs = self.scaler_.fit_transform(X)

        if y is not None:
            self.classes_ = np.unique(y) if classes is None else np.array(classes)
        else:
            self.classes_ = np.array(list(range(2))) if classes is None else np.array(classes)

        # 0-shot case
        if self.mode == '0-shot' or y is None:
            k = len(self.classes_)
            km = KMeans(n_clusters=k, random_state=self.random_state)
            km.fit(Xs)
            self.centroids_ = {self.classes_[i]: km.cluster_centers_[i] for i in range(k)}
            # Estimate std from clusters
            self.std_devs_ = {}
            labels = km.labels_
            for i, cls in enumerate(self.classes_):
                X_cls = Xs[labels == i]
                if len(X_cls) > 1:
                    self.std_devs_[cls] = np.std(X_cls, axis=0)
                else:
                    self.std_devs_[cls] = np.ones(Xs.shape[1]) # Default width
            return self

        # Few-shot initialization
        self._init_centroids_from_examples(Xs, y)
        self.counts_ = {k: max(1, np.sum(y == k)) for k in self.classes_}
        
        # Initial GADs
        self._update_gads(Xs, y)

        # Training loop
        n = len(Xs)
        self.history_ = []
        
        for it in range(self.max_iters):
            errors = []
            # Shuffle or iterate? Original code iterated sequentially. Let's keep sequential for repro.
            for i in range(n):
                xi = Xs[i]
                yi = y[i]
                
                pred_k, _ = self._classify_instance_internal(xi)
                error_i = 0 if pred_k == yi else 1
                errors.append(error_i)

                # Update centroids
                # Update centroids and stats
                self.centroids_[yi], self.m2_[yi] = update_stats(self.centroids_[yi], self.m2_[yi], xi, self.counts_[yi])
                self.counts_[yi] += 1
                
                # Update std_dev
                if self.counts_[yi] > 1:
                    self.std_devs_[yi] = np.sqrt(self.m2_[yi] / (self.counts_[yi] - 1))
                else:
                    self.std_devs_[yi] = np.ones_like(self.centroids_[yi])

                # Optimization: GAD is now updated only at the end of the epoch (per user request)
                # Previously: Recomputed GAD for affected classes (yi and pred_k) here.

            # End of epoch updates
            self._update_gad_nic(Xs, y)
            
            error_entrenamiento = np.mean(errors)
            self.history_.append({'iter': it, 'error': error_entrenamiento, 'gad': self.gad_.copy()})
            
            if error_entrenamiento <= self.tol:
                break
                
        return self

    def predict(self, X):
        """
        Predict classes for X.
        """
        if self.scaler_ is not None:
            Xs = self.scaler_.transform(X)
        else:
            Xs = X
            
        preds = []
        for i in range(len(Xs)):
            pred_k, _ = self._classify_instance_internal(Xs[i])
            
            # Fallback if None (shouldn't happen with current logic but safe to keep)
            if pred_k is None:
                mad_vals = {}
                for k, c in self.centroids_.items():
                    if c is not None:
                        sigma = self.std_devs_.get(k, np.ones_like(c))
                        val_vec = compute_mad(Xs[i], c, sigma)
                        mad_vals[k] = np.mean(val_vec)
                    else:
                        mad_vals[k] = -1.0
                pred_k = max(mad_vals, key=mad_vals.get)
            preds.append(pred_k)
            
        return np.array(preds)

    def predict_proba(self, X):
        """
        Predict class probabilities for X.
        Returns array of shape (n_samples, n_classes).
        """
        if self.scaler_ is not None:
            Xs = self.scaler_.transform(X)
        else:
            Xs = X
            
        probas = []
        for i in range(len(Xs)):
            _, indices = self._classify_instance_internal(Xs[i])
            
            # Extract scores for each class in self.classes_ order
            row_scores = []
            for cls in self.classes_:
                row_scores.append(indices.get(cls, 0.0))
            
            row_scores = np.array(row_scores)
            
            # Normalize to sum to 1 (Softmax-like or simple normalization)
            # Since indices are already "similarity-like" (0 to 1 range roughly), simple normalization might be enough.
            # However, if all are 0, we return uniform.
            total = np.sum(row_scores)
            if total > 0:
                row_probs = row_scores / total
            else:
                row_probs = np.ones(len(self.classes_)) / len(self.classes_)
                
            probas.append(row_probs)
            
        return np.array(probas)

    def _init_centroids_from_examples(self, X, y):
        self.centroids_ = {}
        self.std_devs_ = {}
        self.m2_ = {}
        for k in self.classes_:
            Xk = X[y == k]
            if len(Xk) > 0:
                self.centroids_[k] = np.mean(Xk, axis=0)
                if len(Xk) > 1:
                    self.std_devs_[k] = np.std(Xk, axis=0, ddof=1)
                    # Initialize M2 = variance * (n-1)
                    self.m2_[k] = np.var(Xk, axis=0, ddof=1) * (len(Xk) - 1)
                else:
                    self.std_devs_[k] = np.ones(X.shape[1])
                    self.m2_[k] = np.zeros(X.shape[1])
            else:
                self.centroids_[k] = None
                self.std_devs_[k] = None
                self.m2_[k] = None

    def _update_gads(self, X, y):
        # This function is now mainly a wrapper to trigger the full update
        # We can still store the "self-GAD" (MGAD_k_k) in self.gad_ for reference/plotting
        self._update_gad_nic(X, y)

    def _update_gad_nic(self, X, y):
        self.gad_ = {}
        self.gad_nic_ = {}
        self.mgad_kp_ = {}
        
        # Pre-compute centroids list to avoid dictionary lookups in inner loop
        centroids_list = []
        for p in self.classes_:
            if self.centroids_.get(p) is not None:
                centroids_list.append((p, self.centroids_[p], self.std_devs_[p]))
        
        for k in self.classes_:
            self.mgad_kp_[k] = {}
            Xk = X[y == k]
            n_k = len(Xk)
            if n_k == 0:
                self.gad_nic_[k] = 0.0
                self.gad_[k] = 0.0
                continue
            
            mgad_kp_values = []
            
            for p, cp, sigma_p in centroids_list:
                # Calculate MGAD_{k,p} using helper
                mgad_kp = compute_mgad(Xk, cp, sigma_p, alfa=0.9)
                mgad_kp_values.append(mgad_kp)
                
                # Store MGAD_{k,p}
                self.mgad_kp_[k][p] = mgad_kp
                
                # If p == k, this is the "self-GAD" for the class
                if p == k:
                    self.gad_[k] = mgad_kp
            
            # GAD_NIC_{k} is the average of all MGAD_{k,p}
            if len(mgad_kp_values) > 0:
                self.gad_nic_[k] = float(np.mean(mgad_kp_values))
            else:
                self.gad_nic_[k] = 0.0

    def _classify_instance_internal(self, x):
        """
        Internal classification using current state (centroids, gad_nic).
        Returns best_k, indices_dict
        """
        indices = {}
        
        # Pre-calculate GAD_{p,X} for all centroids p
        # This is GAD of instance x with respect to centroid p
        gad_p_x = {}
        for p, cp in self.centroids_.items():
            if cp is not None:
                sigma = self.std_devs_.get(p, np.ones_like(cp))
                gad_p_x[p] = compute_gad([x], cp, sigma, alfa=0.9)
            else:
                gad_p_x[p] = 0.0

        for k in self.classes_:
            # If we don't have MGAD info for k, skip or 0
            if k not in self.mgad_kp_:
                indices[k] = 0.0
                continue
                
            had_k = 0.0
            # Calculate HAD using helper
            had_k = compute_had(self.mgad_kp_[k], gad_p_x)
            
            # Ei = HAD
            indices[k] = had_k

        # determine class with max index (Ei)
        if not indices:
            return None, indices

        best_k_candidate = max(indices, key=indices.get)
        
        # Check if GAD_{Ei, X} > GAD_NIC(Ei) (Equation 14)
        # gad_p_x contains GAD of instance x to each centroid p
        gad_ei_x = gad_p_x.get(best_k_candidate, 0.0)
        
        if gad_ei_x > self.gad_nic_.get(best_k_candidate, 0.0):
            return best_k_candidate, indices

        # mad_vals contains vectors, need means
        mad_vals = {}
        for k, c in self.centroids_.items():
            if c is not None:
                sigma = self.std_devs_.get(k, np.ones_like(c))
                val_vec = compute_mad(x, c, sigma)
                mad_vals[k] = np.mean(val_vec)
            else:
                mad_vals[k] = -1.0 # Low similarity
        
        best_k = max(mad_vals, key=mad_vals.get)
        return best_k, indices


def run_few_shot(X, y=None, classes=None, mode='few-shot', max_iters=50,
                 tol=1e-4, pre_scaled=False):
    """
    Wrapper function to maintain backward compatibility.
    """
    clf = FewShotClassifier(mode=mode, max_iters=max_iters,
                            tol=tol, pre_scaled=pre_scaled)
    
    clf.fit(X, y, classes=classes)
    
    # Construct results dict to match original output format
    results = {
        'history': clf.history_,
        'centroids': clf.centroids_,
        'gad': clf.gad_,
        'gad_nic': clf.gad_nic_,
        'counts': clf.counts_,
        'scaler': clf.scaler_
    }
    
    # Generate predictions for X (as original script did)
    results['preds'] = clf.predict(X)
    
    # Save predictions CSV (legacy behavior)
    try:
        import csv
        os.makedirs('results', exist_ok=True)
        with open(os.path.join('results', 'predictions.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'true', 'pred'])
            for i in range(len(X)):
                writer.writerow([i, int(y[i]) if y is not None else '', results['preds'][i]])
    except Exception:
        pass

    return results


def plot_results(X, y_true, results, out_prefix='results/result'):
    os.makedirs('results', exist_ok=True)
    scaler = results.get('scaler', None)
    Xs = scaler.transform(X) if scaler is not None else X

    # error over iterations
    history = results.get('history', [])
    if history:
        iters = [h['iter'] for h in history]
        errs = [h['error'] for h in history]
        plt.figure()
        plt.plot(iters, errs, marker='o')
        plt.xlabel('Iteration')
        plt.ylabel('Training error')
        plt.title('Error de entrenamiento por iteración')
        plt.savefig(out_prefix + '_train_error.png')
        plt.close()

    # PCA scatter with centroids
    pca = PCA(n_components=2)
    X2 = pca.fit_transform(Xs)
    centroids = results.get('centroids', {})
    cent2 = {}
    for k, c in centroids.items():
        if c is None:
            continue
        cent2[k] = pca.transform([c])[0]

    plt.figure(figsize=(8,6))
    if y_true is not None:
        sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=y_true, palette='tab10', legend='full', alpha=0.6)
    else:
        sns.scatterplot(x=X2[:,0], y=X2[:,1], color='gray', alpha=0.6)
    for k, c in cent2.items():
        plt.scatter(c[0], c[1], marker='X', s=200, label=f'centroid {k}')
        plt.text(c[0]+0.02, c[1]+0.02, str(k), fontsize=12)
    plt.title('PCA: puntos y centroides')
    plt.savefig(out_prefix + '_pca_centroids.png')
    plt.close()

    # Confusion-like display if labels
    if y_true is not None:
        from sklearn.metrics import accuracy_score
        preds = results.get('preds', None)
        acc = accuracy_score(y_true, preds)
        plt.figure()
        plt.bar(['accuracy'], [acc])
        plt.ylim(0,1)
        plt.title(f'Accuracy: {acc:.3f}')
        plt.savefig(out_prefix + '_accuracy.png')
        plt.close()

    print('Graficas guardadas en carpeta results/')


def evaluate_and_plot(X, y_true, results, out_path='results/final_classification.png'):
    """Genera una imagen con dos paneles: etiquetas verdaderas y etiquetas predichas (PCA 2D),
    y guarda además la matriz de confusión y el reporte en archivos.
    También imprime métricas en consola.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    scaler = results.get('scaler', None)
    Xs = scaler.transform(X) if scaler is not None else X
    preds = results.get('preds', None)
    if preds is None:
        print('No hay predicciones en results para evaluar')
        return

    # PCA 2D
    pca = PCA(n_components=2)
    X2 = pca.fit_transform(Xs)

    centroids = results.get('centroids', {})
    cent2 = {}
    for k, c in centroids.items():
        if c is None:
            continue
        cent2[k] = pca.transform([c])[0]

    labels = np.unique(np.concatenate([y_true, preds]))

    # figure with 3 subplots: true, predicted, confusion heatmap
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=y_true, palette='tab10', legend=False, ax=axes[0], alpha=0.7)
    axes[0].set_title('Etiquetas verdaderas')

    sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=preds, palette='tab10', legend=False, ax=axes[1], alpha=0.7)
    axes[1].set_title('Etiquetas predichas')

    # plot centroids on predicted plot
    for k, c in cent2.items():
        axes[1].scatter(c[0], c[1], marker='X', s=200, edgecolor='k')
        axes[1].text(c[0]+0.02, c[1]+0.02, str(k), fontsize=12)

    # confusion matrix
    cm = confusion_matrix(y_true, preds, labels=labels)
    ax = axes[2]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicho')
    ax.set_ylabel('Verdadero')
    ax.set_title('Matriz de confusión')

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    # metrics
    acc = accuracy_score(y_true, preds)
    report = classification_report(y_true, preds, zero_division=0)
    print('\nEvaluación final:')
    print(f'Accuracy: {acc:.4f}')
    print('Classification report:\n')
    print(report)

    # save textual report
    rep_path = out_path.replace('.png', '_report.txt')
    with open(rep_path, 'w') as f:
        f.write(f'Accuracy: {acc:.4f}\n\n')
        f.write(report)
    print(f'Evaluación guardada en {out_path} y {rep_path}')





if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to CSV dataset')
    parser.add_argument('--label-col', default=None, help='Name or index of label column (0-based). If omitted, tries last column')
    parser.add_argument('--mode', choices=['0-shot','few-shot'], default='few-shot')
    parser.add_argument('--max-iters', type=int, default=30)
    parser.add_argument('--tol', type=float, default=1e-3)
    parser.add_argument('--pre-scaled', action='store_true', help='If set, input X is assumed already scaled and no StandardScaler is applied')
    args = parser.parse_args()

    df = pd.read_csv(args.csv, sep=None, engine='python')
    # determine label
    if args.label_col is None:
        label_col = df.columns[-1]
    else:
        try:
            idx = int(args.label_col)
            label_col = df.columns[idx]
        except Exception:
            label_col = args.label_col
    print('Usando label_col =', label_col)

    # features
    X = df.drop(columns=[label_col]).values
    y = df[label_col].values if label_col in df.columns else None

    results = run_few_shot(X, y=y, mode=args.mode, max_iters=args.max_iters,
                           tol=args.tol, pre_scaled=args.pre_scaled)
    plot_results(X, y, results, out_prefix=f'results/{os.path.basename(args.csv)}')
    # additional evaluation and combined figure
    try:
        evaluate_and_plot(X, y, results, out_path=f'results/{os.path.basename(args.csv)}_final_classification.png')
    except Exception as e:
        print('Error al generar evaluación adicional:', e)

    print('Fin.')
