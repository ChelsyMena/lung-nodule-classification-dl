import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score, roc_auc_score,
    confusion_matrix, average_precision_score
)
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','grid','no-latex'])
import seaborn as sns
import joblib

# Load training data
# data = np.genfromtxt("hybrid_dl\\datasets\\new_train_resnet_0.6.csv", delimiter=",", skip_header=1)
# X = data[:, :-1]
# y = data[:, -1]

# # Split into train/validation
# X_train, X_val, y_train, y_val = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# Define parameter grid for LogisticRegression
# param_grid = {
#     'C': [0.01, 0.1, 1, 10, 100],
#     'penalty': ['l2', 'none'],
#     'solver': ['lbfgs', 'saga'],
#     'max_iter': [1000, 5000, 10000],
#     'tol': [1e-4, 1e-3, 1e-2]
# }

# 5-fold cross-validation with grid search
# logreg = LogisticRegression(random_state=42)
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# grid = GridSearchCV(logreg, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1)
# grid.fit(X_train, y_train)

# print("Best parameters:", grid.best_params_)
# print("Best cross-validation accuracy:", grid.best_score_)
# # Save the best model
# joblib.dump(grid.best_estimator_, "hybrid_dl\\logreg_best_model.joblib")

# Evaluate on validation set
# best_svc = grid.best_estimator_
# y_val_pred = best_svc.predict(X_val)
# y_val_decision = best_svc.decision_function(X_val)

# acc = accuracy_score(y_val, y_val_pred)
# recall = recall_score(y_val, y_val_pred)
# precision = precision_score(y_val, y_val_pred)
# f1 = f1_score(y_val, y_val_pred)
# roc_auc = roc_auc_score(y_val, y_val_decision)
# pr_auc = average_precision_score(y_val, y_val_decision)
# tn, fp, fn, tp = confusion_matrix(y_val, y_val_pred).ravel()
# specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

# print(f"Validation Accuracy: {acc:.3f}")
# print(f"Validation Recall (Sensitivity): {recall:.3f}")
# print(f"Validation Specificity: {specificity:.3f}")
# print(f"Validation Precision: {precision:.3f}")
# print(f"Validation F1-score: {f1:.3f}")
# print(f"Validation ROC-AUC: {roc_auc:.3f}")
# print(f"Validation PR-AUC: {pr_auc:.3f}")

# # Confusion matrix plot
# plt.figure(figsize=(6, 5))
# sns.heatmap(confusion_matrix(y_val, y_val_pred), annot=True, fmt='d', cmap='Blues', cbar=False,
#             xticklabels=['Predicted 0', 'Predicted 1'],
#             yticklabels=['Actual 0', 'Actual 1'],
#             annot_kws={"size": 16})
# plt.xlabel('Predicted Label', fontsize=16)
# plt.ylabel('True Label', fontsize=16)
# plt.title('Validation Confusion Matrix', fontsize=18)
# plt.tight_layout()
# plt.savefig("hybrid_dl\\datasets\\train_confusion_matrix_resnet.pdf", format='pdf', bbox_inches='tight')

# --- Final test set evaluation ---
for eps in [0.4, 0.6, 0.8]:
    test_df = pd.read_csv(f"hybrid_dl\\datasets\\new_valid_trans_{eps}.csv")
    X_test = test_df.drop(columns=["label"]).values
    y_test = test_df["label"].values

    #read model
    best_svc = joblib.load(f"hybrid_dl\\models\\best_model_new_train_trans_{eps}.joblib")

    y_test_pred = best_svc.predict(X_test)
    y_test_decision = best_svc.decision_function(X_test)

    acc = accuracy_score(y_test, y_test_pred)
    recall = recall_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_decision)
    pr_auc = average_precision_score(y_test, y_test_decision)
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f"\n--- Test Set Metrics with eps {eps} ---")
    print(f"Test Accuracy: {acc:.3f}")
    print(f"Test Recall (Sensitivity): {recall:.3f}")
    print(f"Test Specificity: {specificity:.3f}")
    print(f"Test Precision: {precision:.3f}")
    print(f"Test F1-score: {f1:.3f}")
    print(f"Test ROC-AUC: {roc_auc:.3f}")
    print(f"Test PR-AUC: {pr_auc:.3f}")

    # Confusion matrix plot for test set
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_test, y_test_pred), annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Predicted 0', 'Predicted 1'],
                yticklabels=['Actual 0', 'Actual 1'],
                annot_kws={"size": 16})
    plt.xlabel('Predicted Label', fontsize=16)
    plt.ylabel('True Label', fontsize=16)
    plt.title('Test Confusion Matrix', fontsize=18)
    plt.savefig(f"hybrid_dl\\figures\\confusion_matrix_trans_{eps}.pdf", format='pdf', bbox_inches='tight')