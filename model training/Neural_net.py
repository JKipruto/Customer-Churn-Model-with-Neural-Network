import joblib
import pandas as pd

y_train = joblib.load("y_train.pkl")
y_train = pd.DataFrame(y_train)

print(y_train.columns)
