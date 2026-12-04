import joblib
import pandas as pd


x_train = pd.DataFrame(joblib.load("x_train.pkl"))
y_train = pd.DataFrame(joblib.load("y_train.pkl"))
print(x_train.shape)

x_test = pd.DataFrame(joblib.load("x_test.pkl"))
y_test = pd.DataFrame(joblib.load("y_test.pkl"))
print(y_test.shape)
print(y_test.columns)
