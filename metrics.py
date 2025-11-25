import torch
import numpy as np
import scipy
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix, accuracy_score


def get_confusion_matrix(y_pred, y):
    # Apply sigmoid and threshold at 0.5
    y_pred = torch.sigmoid(y_pred) > 0.5
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy().flatten()
    y_pred = y_pred.detach().cpu().numpy().flatten()
    return confusion_matrix(y, y_pred)
 
## Calibration Metrics for Classification/Regression

def ECE(y_pred, y_true, normalize=False, n_bins=5):
    """Expected Calibration Error for classifiers using BCEWithLogitsLoss"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy().flatten()
    if isinstance(y_pred, torch.Tensor):
        y_pred = torch.sigmoid(y_pred).detach().cpu().numpy().flatten()

    frac_pos, mean_pred_proba = calibration_curve(y_true, y_pred, normalize=normalize, n_bins=n_bins)
    confidence_hist, _ = np.histogram(y_pred, bins=n_bins, range=(0, 1))

    if len(confidence_hist) > len(frac_pos):
        print('Not enough data to compute confidence in all bins. NaN returned')
        return np.nan

    score = np.sum(confidence_hist * np.abs(frac_pos - mean_pred_proba) / len(y_pred))
    return score


def AUCE(y_mean, y_std, y_true, n_bins=100):
    """Metric to compute calibration error for regression model as defined in
       Evaluating Scalable Bayesian Deep Learning Methods for Robust Computer Vision, CVPR 2020
       We assume y ~ N(y_mean, y_std**2)
    """
    y_mean = np.array(y_mean).reshape(1, -1)
    y_std = np.array(y_std).reshape(1, -1)
    y_true = np.array(y_true).reshape(1, -1)
    confidences = np.arange(1.0/n_bins, 1, 1.0/n_bins).reshape(n_bins-1, 1) # shape (n_bins,1)
    # shape (n_bins, n_samples)
    lower_scores = y_mean - scipy.stats.norm.ppf((confidences+1)/2.0) * y_std # shape (n_bins, n_samples)
    upper_scores = y_mean + scipy.stats.norm.ppf((confidences+1)/2.0) * y_std # shape (n_bins, n_samples)
    coverage = np.count_nonzero(np.logical_and(y_true >= lower_scores, y_true <= upper_scores), axis=1)/y_mean.size # shape (n_bins,)
    abs_error = np.abs(coverage - confidences.reshape(n_bins-1))
    score = np.trapz(y=abs_error, x=confidences.reshape(n_bins-1)) # Area Under Curve
    return score


## Metrics for Classification
def roc_auc(y_pred, y):
    y = y.detach().cpu().numpy().flatten()
    y_pred = torch.sigmoid(y_pred).detach().cpu().numpy().flatten()
    return roc_auc_score(y, y_pred)


def accuracy(y_pred, y):
    y_pred = torch.sigmoid(y_pred) > 0.5
    y_pred = y_pred.detach().cpu().numpy().flatten()
    y = y.detach().cpu().numpy().flatten()
    return accuracy_score(y, y_pred)

def balanced_accuracy(y_pred, y):
    y_pred = torch.sigmoid(y_pred) > 0.5
    y_pred = y_pred.detach().cpu().numpy().flatten()
    y = y.detach().cpu().numpy().flatten()
    return balanced_accuracy_score(y, y_pred)


# True Positive Rate = TP/P (also called Recall)
def sensitivity(y_pred, y, positive_label=1):
    y_pred = torch.sigmoid(y_pred) > 0.5
    y_pred = y_pred.detach().cpu().numpy().flatten()
    y = y.detach().cpu().numpy().flatten()
    TP = np.sum((y_pred == positive_label) & (y == positive_label))
    P = np.sum(y == positive_label)
    return float(TP / P) if P > 0 else 0.0


# True Negative Rate = TN/N
def specificity(y_pred, y, negative_label=0):
    y_pred = torch.sigmoid(y_pred) > 0.5
    y_pred = y_pred.detach().cpu().numpy().flatten()
    y = y.detach().cpu().numpy().flatten()
    TN = np.sum((y_pred == negative_label) & (y == negative_label))
    N = np.sum(y == negative_label)
    return float(TN / N) if N > 0 else 0.0


## Metrics for Regression

def MAE(y_pred, y):
    mae = torch.mean(torch.abs(y_pred - y)).detach().cpu().numpy()
    return float(mae)


def RMSE(y_pred, y):
    rmse = torch.sqrt(torch.mean((y_pred - y)**2)).detach().cpu().numpy()
    return float(rmse)


def pearson_correlation(y_pred, y):
    mean_ypred = torch.mean(y_pred)
    mean_y = torch.mean(y)
    ypredm = y_pred.sub(mean_ypred)
    ym = y.sub(mean_y)
    r_num = ypredm.dot(ym).detach().cpu().numpy()
    r_den = (torch.norm(ypredm, 2) * torch.norm(ym, 2)).detach().cpu().numpy()
    if r_den == 0.0:
        return 0.0
    r_val = r_num / r_den
    return r_val


METRICS = {
    ## CLASSIF
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "specificity": specificity,
    "sensitivity": sensitivity,
    "roc_auc": roc_auc  # cf. scikit doc: " The binary case expects a shape (n_samples,), and the scores
    # # must be the scores of the class with the greater label."
    # ## REGRESSION
    # "mae": MAE,
    # "RMSE": RMSE,
    # "correlation": pearson_correlation
}