"""Example plug-in trainer (non-tree) showing the contract other training code follows.

    python -m mlops.train --task ip90 --trainer mlops.examples.logreg_trainer:train

Non-tree models get model-agnostic SHAP drivers (permutation explainer over the stored background sample).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train(X_train, y_train, X_valid, y_valid, task):
    if task.kind != "classification":
        raise ValueError("example trainer is classification-only")
    cat = [c for c in X_train.columns if str(X_train[c].dtype) == "category"]
    num = [c for c in X_train.columns if c not in cat]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    params = {"C": 0.05, "class_weight": None, "max_iter": 2000}
    model = make_pipeline(pre, LogisticRegression(**params))
    model.fit(X_train, y_train)
    return model, params
