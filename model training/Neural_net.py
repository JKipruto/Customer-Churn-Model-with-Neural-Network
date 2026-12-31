import joblib
import pandas as pd
import mlflow
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import torch.optim as optim
from torchmetrics.classification import BinaryRecall, BinaryPrecision, BinaryF1Score, BinaryAUROC, BinaryConfusionMatrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier

print(sys.executable)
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

x_val = torch.tensor(x_val.to_numpy(), dtype=torch.float32).to(device)
y_val = torch.tensor(
    y_val.to_numpy(), dtype=torch.float32).view(-1, 1).to(device)

x_test = torch.tensor(x_test.to_numpy(), dtype=torch.float32).to(device)
y_test = torch.tensor(
    y_test.to_numpy(), dtype=torch.float32).view(-1, 1).to(device)

train_data = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_data, shuffle=True, batch_size=4000)


class FFNN(nn.Module):
    def __init__(self, input=11, hid1=64, hid2=64, hid3=64, hid4=32, dropout=0.5):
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


torch.manual_seed(seed)

model = FFNN(input=x_train.shape[1]).to(device)
print(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 100
patience = 10
best_val_loss = float("inf")
epoch_without_improvement = 0

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()*xb.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        val_loss = criterion(val_logits, y_val).item()
        pred = (torch.sigmoid(val_logits) > 0.5).float()

        val_recall = ((pred * y_val).sum() / y_val.sum()).item()
    print(
        f"Epoch {epoch+1}: train {train_loss:.4f} | val {val_loss:.4f} | recall {val_recall:.3f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epoch_without_improvement = 0
        torch.save(model.state_dict(), "best_model.pt")

    else:
        epoch_without_improvement += 1
        if epoch_without_improvement >= patience:
            print("Out of patience hence early stopping")
            break

model.load_state_dict(torch.load("best_model.pt", map_location=device))

model.eval()
with torch.no_grad():
    test_logits = model(x_test)

prob = torch.sigmoid(test_logits)
target = y_test.int()

recall = BinaryRecall().to(device)(prob, target).item()
precision = BinaryPrecision().to(device)(prob, target).item()
F1_Score = BinaryF1Score().to(device)(prob, target).item()
ROC_AUC = BinaryAUROC().to(device)(prob, target).item()
confusion_matrix = BinaryConfusionMatrix().to(
    device)(prob, target).cpu().numpy()

metrics = {
    "Recall": recall,
    "Precision": precision,
    "F1_Score": F1_Score,
    "ROC_AUC": ROC_AUC
}

metrics_df = pd.DataFrame(metrics, index=["Test"])
print(metrics_df)
print(confusion_matrix)

mlflow.set_experiment("Confusion Matrix Heatmap")
with mlflow.start_run(run_name="Confusion_matrix_heatmap_outside_the_notebook"):
    mlflow.log_metrics(metrics)
    plt.figure(figsize=(6, 6))
    plt.title("Confusion Heatmap for the Neural Network")
    sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=[
                "Stay", "Churned"], yticklabels=["Stay", "Churned"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    mlflow.log_figure(
        plt.gcf(), "evaluation/Confusion_matrix_for_neural_net.png")
    plt.show()

print(Path.cwd())
print((Path.cwd().parent / "Artifacts").exists())
print((Path.cwd() / "Customer churn" / "Artifacts").exists())

ARTIFACTS = Path.cwd().parent / "Artifacts"
print(Path.cwd())
print(ARTIFACTS.exists())

torch.save(
    {
        "state_dict": model.state_dict(),
        "input_size": x_train.shape[1],
        "hidden_sizes": (64, 64, 64, 32),
        "dropout": 0.2,
        "threshold": 0.5,
    },
    ARTIFACTS / "churn_model.pt",
)
