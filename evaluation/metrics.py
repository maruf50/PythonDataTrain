from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

DISEASE_NAMES = ["DR", "AMD", "Glaucoma"]

def compute_binary_metrics(
    y_true: np.ndarray, 
    y_pred_prob: np.ndarray, 
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Computes diagnostic metrics for a single disease target on valid (non-masked) samples.
    """
    # Filter out missing/unknown labels (values < 0 or NaN)
    valid_idx = (~np.isnan(y_true)) & (y_true >= 0)
    y_true_valid = y_true[valid_idx].astype(int)
    y_prob_valid = y_pred_prob[valid_idx]

    metrics = {
        "AUROC": np.nan,
        "AUPRC": np.nan,
        "Sensitivity": np.nan,
        "Specificity": np.nan,
        "FNR": np.nan,
        "Support_Pos": int(np.sum(y_true_valid == 1)),
        "Support_Neg": int(np.sum(y_true_valid == 0)),
        "Total_Valid": int(len(y_true_valid)),
    }

    if len(np.unique(y_true_valid)) < 2:
        # Cannot calculate AUROC/AUPRC if only one class is present in valid split
        return metrics

    # Discrimination metrics
    metrics["AUROC"] = float(roc_auc_score(y_true_valid, y_prob_valid))
    metrics["AUPRC"] = float(average_precision_score(y_true_valid, y_prob_valid))

    # Threshold-based operational metrics
    y_pred_bin = (y_prob_valid >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_valid, y_pred_bin, labels=[0, 1]).ravel()

    # Sensitivity / Recall / TPR = TP / (TP + FN)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # Specificity / TNR = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    # False Negative Rate (FNR) = FN / (TP + FN) = 1 - Sensitivity
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    metrics["Sensitivity"] = float(sensitivity)
    metrics["Specificity"] = float(specificity)
    metrics["FNR"] = float(fnr)

    return metrics


def evaluate_retinal_predictions(
    y_true: np.ndarray, 
    y_probs: np.ndarray, 
    disease_names: Optional[List[str]] = None,
    threshold: float = 0.5
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates multi-label retinal predictions across all diseases and computes macro averages.
    
    Args:
        y_true: Target matrix of shape (N, C), unknown entries marked with -1 or NaN
        y_probs: Predicted sigmoid probabilities of shape (N, C)
        disease_names: List of disease label names
        threshold: Classification decision boundary (default: 0.5)
        
    Returns:
        Dictionary with per-disease evaluation and macro-average metrics.
    """
    if disease_names is None:
        disease_names = DISEASE_NAMES

    num_classes = y_true.shape[1]
    results = {}
    
    macro_accumulators = {
        "AUROC": [],
        "AUPRC": [],
        "Sensitivity": [],
        "Specificity": [],
        "FNR": []
    }

    for i in range(num_classes):
        name = disease_names[i] if i < len(disease_names) else f"Disease_{i}"
        disease_metrics = compute_binary_metrics(y_true[:, i], y_probs[:, i], threshold=threshold)
        results[name] = disease_metrics

        for key in macro_accumulators:
            val = disease_metrics[key]
            if not np.isnan(val):
                macro_accumulators[key].append(val)

    # Compute Macro Averages
    results["Macro_Average"] = {
        key: float(np.mean(vals)) if len(vals) > 0 else np.nan
        for key, vals in macro_accumulators.items()
    }
    
    return results
