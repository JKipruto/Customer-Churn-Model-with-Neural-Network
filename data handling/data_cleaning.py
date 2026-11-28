import pandas as pd
import os

file = "customer_churn_dataset.csv"

if os.path.exists(file):
    print("file available")
    data = pd.read_csv(file)
    print(data.head())

else:
    raise FileNotFoundError(f"File {file} not found kindly check.")
