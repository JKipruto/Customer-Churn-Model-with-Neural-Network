import joblib
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import dataloader
import torch.functional as F
import torch.optim as optim

x_train = pd.DataFrame(joblib.load("x_train.pkl"))
y_train = pd.DataFrame(joblib.load("y_train.pkl"))
print(x_train.shape)

x_test = pd.DataFrame(joblib.load("x_test.pkl"))
y_test = pd.DataFrame(joblib.load("y_test.pkl"))
print(y_test.shape)
print(y_test.columns)

x_train = torch.tensor(x_train)
y_train = torch.tensor(y_train)

print(y_train[0:4])
