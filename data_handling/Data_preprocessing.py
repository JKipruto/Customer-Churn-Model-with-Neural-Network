import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

randomstate = 42
if os.path.exists("Clean_dataset.csv"):
    data = pd.read_csv("Clean_dataset.csv")
    class_balance = data["Churn"].value_counts(normalize=True)*100
    print(class_balance)

    x = data.drop(columns="Churn")
    y = data["Churn"]

    print(x.columns)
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
            ("Encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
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

    processor = ColumnTransformer(
        [
            ("numeric_col", scaler_pipeline, numerical_col),
            ("OneHE", one_hot_pipe, [categorical_col[-1]]),
            ("Ordinal", ordinal_pipe, categorical_col[:-1])
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=randomstate,
        stratify=y
    )

    x_train = processor.fit_transform(x_train)
    x_test = processor.transform(x_test)
    df = pd.DataFrame(x_train)
    print(df.head())

    joblib.dump(x_train, "x_train.pkl")
    joblib.dump(x_test, "x_test.pkl")
    joblib.dump(y_train, "y_train.pkl")
    joblib.dump(y_test, "y_test.pkl")
    joblib.dump(processor, "Artifacts/Preprocessor.pkl")

else:
    raise FileNotFoundError("File not found kindly check")
