import joblib
import os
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

models_tuning = {
    "Destree": (DecisionTreeClassifier(random_state=random), "grid", {"model__max_leaf_nodes": leaf_nodes, "model__max_depth": max_depth}, None)
}
