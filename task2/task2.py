import copy
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

data = load_breast_cancer()
X = data.data
y = data.target

xtrain, xval, ytrain, yval = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# fit the scaler only on train data
scaler = StandardScaler()
xtrain = scaler.fit_transform(xtrain)
xval = scaler.transform(xval)


class CsvDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


trainset = CsvDataset(xtrain, ytrain)
valset = CsvDataset(xval, yval)

trainloader = DataLoader(trainset, batch_size=32, shuffle=True)
valloader = DataLoader(valset, batch_size=32, shuffle=False)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(30, 64)
        self.norm1 = nn.BatchNorm1d(64)
        self.layer2 = nn.Linear(64, 32)
        self.norm2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.layer1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.norm2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        x = self.sigmoid(x)
        return x


model = MLP()

count = 0
for p in model.parameters():
    count = count + p.numel()
print("Params:", count)


def accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            out = out.squeeze(1)
            preds = out > 0.5
            preds = preds.float()
            same = preds == y
            same = same.sum()
            correct = correct + same.item()
            total = total + len(y)
    return correct / total


lossfunction = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

bestacc = 0
bestepoch = 0
beststate = None
patience = 5
wait = 0

for epoch in range(1, 41):
    model.train()
    totalloss = 0
    for x, y in trainloader:
        optimizer.zero_grad()
        out = model(x)
        out = out.squeeze(1)
        loss = lossfunction(out, y)
        loss.backward()
        optimizer.step()
        totalloss = totalloss + loss.item()

    trainloss = totalloss / len(trainloader)
    valacc = accuracy(model, valloader)
    print("Epoch", epoch, "train loss", round(trainloss, 4), "val accuracy", round(valacc, 4))

    if valacc > bestacc:
        bestacc = valacc
        bestepoch = epoch
        beststate = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait = wait + 1

    # early stopping: stop if no improvement for 5 epochs
    if wait == patience:
        print("Early stopping at epoch", epoch)
        break

print("Best val accuracy", round(bestacc, 4), "at epoch", bestepoch)

torch.save(beststate, "mlp.pt")

newmodel = MLP()
newmodel.load_state_dict(torch.load("mlp.pt"))
newmodel.eval()

reloadacc = accuracy(newmodel, valloader)
print("Reloaded model accuracy:", round(reloadacc, 4))

if reloadacc == bestacc:
    print("Accuracy is identical")
else:
    print("Accuracy is different")

logistic = LogisticRegression(max_iter=1000)
logistic.fit(xtrain, ytrain)
logpreds = logistic.predict(xval)
logacc = accuracy_score(yval, logpreds)
print("Logistic regression accuracy:", round(logacc, 4))