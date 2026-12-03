import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import mlflow
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

if os.path.exists("Clean_dataset.csv"):
    data = pd.read_csv("Clean_dataset.csv")
    class_balance = data["Churn"].value_counts(normalize=True)*100
    print(class_balance)

    x = data.drop(columns="Churn")
    y = data["Churn"]

    numerical_col = ["Age", "Tenure", "Usage Frequency", "Support Calls",
                     "Payment Delay", "Total Spend", "Last Interaction"]

    categorical_col = ["Subscription Type", "Contract Length", "Gender"]

    print(categorical_col[-1])

    scaler_pipeline = Pipeline(
        [
            ("scaler", StandardScaler())
        ]
    )

    one_hot_pipe = Pipeline(
        [
            ("Encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    ordinal_pipe = Pipeline(
        [
            ("Encoder", OrdinalEncoder(
                categories=[
                    ["Basic", "Standard", "Premium"],
                    ["Monthly", "Quarterly", "Annual"]
                ],
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ))
        ]
    )

    Processor = ColumnTransformer(
        [
            ("numeric_col", scaler_pipeline, numerical_col),
            ("OneHE", one_hot_pipe, categorical_col[-1]),
            ("Ordinal", ordinal_pipe, categorical_col[:-1])
        ]
    )


else:
    raise FileNotFoundError("File not found kindly check")
