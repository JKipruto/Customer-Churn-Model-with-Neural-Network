import pandas as pd
import os

file = "dataset.csv"

if os.path.exists(file):
    print("file available")
    data = pd.read_csv(file)
    print(data.columns)
    print(data.shape)
    print(data.head())
    print(data.info())
    print(data.describe())
    print(data.isna().sum())
    print(data.isnull().sum().sum())
    print("duplicates", data.duplicated().sum())

    data = data.dropna(axis=0)
    data = data.drop_duplicates()
    print(data.isna().sum().sum())
    print(data.isnull().sum().sum())

    data = data.drop("CustomerID", axis=1)
    data["Churn"].astype(int)
    print(data.shape)
    data.to_csv("Clean_dataset.csv", index=False)

else:
    raise FileNotFoundError(f"File {file} not found kindly check.")
