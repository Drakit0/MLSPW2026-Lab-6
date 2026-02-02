import numpy as np


def evaluate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                     positive_label: int = 1) -> dict:
    """
    Calculate various evaluation metrics for a classification model.

    Args:
        y_true (np.ndarray): True labels of the data.
        y_pred (np.ndarray): Predicted labels by the model.
        positive_label (int): The label considered as the positive class. Defaults to 1.

    Returns:
        dict: A dictionary containing various evaluation metrics.

    Metrics Calculated:
        - Confusion Matrix: [[TN, FP], [FN, TP]]
        - Accuracy: (TP + TN) / (TP + TN + FP + FN)
        - Precision: TP / (TP + FP)
        - Recall (Sensitivity): TP / (TP + FN)
        - Specificity: TN / (TN + FP)
        - F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
    """
    y_true_mapped = np.array([1 if label == positive_label else 0 for label in y_true])
    y_pred_mapped = np.array([1 if label == positive_label else 0 for label in y_pred])

    TP = np.sum((y_true_mapped == 1) & (y_pred_mapped == 1))
    TN = np.sum((y_true_mapped == 0) & (y_pred_mapped == 0))
    FP = np.sum((y_true_mapped == 0) & (y_pred_mapped == 1))
    FN = np.sum((y_true_mapped == 1) & (y_pred_mapped == 0))
    
    accuracy = (TP + TN) / (TP + TN + FP + FN)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0

    recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'Confusion Matrix': [[TN, FP], [FN, TP]],
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1 Score': f1
    }
