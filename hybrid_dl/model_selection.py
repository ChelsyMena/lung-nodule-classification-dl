import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import glob
from lazypredict.Supervised import LazyClassifier
import joblib

# Load features and labels
csv_files = glob.glob("hybrid_dl\\datasets\\*.csv")
csv_files = [file for file in csv_files if "new_train_trans" in file and "aug" not in file]
#csv_files = ["hybrid_dl\\datasets\\new_train_resnet_aug_0.2.csv"]

all_results = []
for file in csv_files:
    df = pd.read_csv(file)
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    # Split into train/validation for quick test
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
    models, predictions = clf.fit(X_train, X_val, y_train, y_val)

    dataset_name = file.split("\\")[-1].replace(".csv", "")
    models["dataset"] = dataset_name

    all_results.append(models)

    best_model_name = models['F1 Score'].idxmax()
    model_dictionary = clf.provide_models(X_train, X_val, y_train, y_val)
    trained_model = model_dictionary[best_model_name]
    joblib.dump(trained_model, f"hybrid_dl\\models\\best_model_{dataset_name}.joblib")

final_df = pd.concat(all_results, ignore_index=False)
final_df.to_csv("hybrid_dl\\models\\lazyclassifier_results_trans.csv")