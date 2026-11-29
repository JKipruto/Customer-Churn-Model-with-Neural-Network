import pandas as pd
import os

file = "dataset.csv"

if os.path.exists(file):
    print("file available")
    data = pd.read_csv(file)
    print(data.head())
    print(data.info())
    print(data.describe())
    print(data.isna().sum())
    print(data.isnull().sum())

else:
    raise FileNotFoundError(f"File {file} not found kindly check.")
