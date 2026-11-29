import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split

if os.path.exists("Clean_dataset.csv"):
    data = pd.read_csv("Clean_dataset.csv")
    class_balance = data["Churn"].value_counts(normalize=True)*100
    print(class_balance)

    x = data.drop(columns="Churn")
    y = data["Churn"]

    numerical_col = ["Age", "Tenure", "Usage Frequency", "Support Calls",
                     "Payment Delay", "Total Spend", "Last Interaction"]

    categorical_col = ["Subscription Type", "Contract Length", "Gender"]


else:
    raise FileNotFoundError("File not found kindly check")
