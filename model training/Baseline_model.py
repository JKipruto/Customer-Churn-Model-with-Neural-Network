import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier

random = 42
x_train = joblib.load("x_train.pkl")
x_test = joblib.load("x_test.pkl")

y_train = joblib.load("y_train.pkl")
y_test = joblib.load("y_test.pkl")

print(x_train.dtype)

max_depth = np.arange(5, 15)
leaf_nodes = np.arange(40, 75, 5)
min_child_weight = np.arange(1, 10)
gamma = np.arange(0, 5)
n_est = np.arange(100, 1000, 10)
subsample = np.linspace(0.6, 1.0, 5)
reg_alpha = np.arange(0, 10)
reg_lambda = np.logspace(-2, 1, 10)
colsample_bytree = np.arange(0.6, 1.0)


models_tuning = {
    "Destree": (DecisionTreeClassifier(random_state=random), "grid", {"model__max_leaf_nodes": leaf_nodes, "model__max_depth": max_depth}, None),
    "XGBoost": (XGBClassifier(early_stopping_rounds=50, eval_metric="logloss"), "random", {"model__max_depth": max_depth,
                                                                                           "model__leaf_nodes": leaf_nodes,
                                                                                           "model__min_child_weight": min_child_weight,
                                                                                           "model__gamma": gamma,
                                                                                           "model__n_estimators": n_est,
                                                                                           "model__subsample": subsample,
                                                                                           "model__reg_alpha": reg_alpha,
                                                                                           "model__reg_lambda": reg_lambda,
                                                                                           "model__colsample_bytree": colsample_bytree}, 12)
}
