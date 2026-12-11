import joblib
import pandas as pd
import mlflow
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import torch.optim as optim

seed = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

x_train = pd.DataFrame(joblib.load("x_train.pkl"))
y_train = pd.DataFrame(joblib.load("y_train.pkl"))
print(x_train.shape)

x_test = pd.DataFrame(joblib.load("x_test.pkl"))
y_test = pd.DataFrame(joblib.load("y_test.pkl"))
print(y_test.shape)
print(y_test.columns)

x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.15, stratify=y_train, random_state=seed)
print(x_val.shape)

x_train = torch.tensor(x_train.to_numpy(), dtype=torch.float32)
y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32).view(-1, 1)

x_val = torch.tensor(x_val.to_numpy(), dtype=torch.float32)
y_val = torch.tensor(y_val.to_numpy(), dtype=torch.float32).view(-1, 1)

x_test = torch.tensor(x_test.to_numpy(), dtype=torch.float32)
y_test = torch.tensor(y_test.to_numpy(), dtype=torch.float32).view(-1, 1)

train_data = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_data, shuffle=True, batch_size=256)

val_data = TensorDataset(x_val, y_val)
val_loader = DataLoader(val_data, batch_size=300, shuffle=False)

test_data = TensorDataset(x_test, y_test)
test_loader = DataLoader(test_data, batch_size=512, shuffle=False)


class FFNN(nn.Module):
    def __init__(self, input=11, hid1=64, hid2=64, hid3=64, hid4=32, dropout=0.2):
        super(FFNN, self).__init__()

        self.fc1 = nn.Linear(input, hid1)
        self.fc2 = nn.Linear(hid1, hid2)
        self.fc3 = nn.Linear(hid2, hid3)
        self.fc4 = nn.Linear(hid3, hid4)
        self.out = nn.Linear(hid4, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = F.relu(self.fc4(x))
        x = self.dropout(x)

        return self.out(x)


model = FFNN()
criterion = nn.BCELoss()
