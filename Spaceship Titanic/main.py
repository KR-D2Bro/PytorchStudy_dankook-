import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

class MLP(nn.Module):
    def __init__(self, input_size):
        super(MLP, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_size, 70),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(70, 70),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(70,35),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(35, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.layer(x)

input_size = 35 # 임시 값. input 노드의 갯수
model = MLP(input_size)
criterion = nn.BCELoss() # binary cross entropy Loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 50

X_train = pd.read_csv('./data/X_train.csv')
Y_train = pd.read_csv('./data/y_train.csv')
X_valid = pd.read_csv('./data/X_val.csv')
Y_valid = pd.read_csv('./data/y_val.csv')
X_test = pd.read_csv('./data/X_test.csv')

passenger_ids = X_test['PassengerId'].copy()
X_train.drop('PassengerId', axis=1, inplace=True)
X_valid.drop('PassengerId', axis=1, inplace=True)
X_test.drop('PassengerId', axis=1, inplace=True)

X_train = X_train.replace({'True': 1, 'False': 0})
X_valid = X_valid.replace({'True': 1, 'False': 0})

X_train = X_train.astype(np.float32).to_numpy(copy=True)
Y_train = Y_train.astype(np.float32).to_numpy(copy=True)
X_valid = X_valid.astype(np.float32).to_numpy(copy=True)
Y_valid = Y_valid.astype(np.float32).to_numpy(copy=True)
X_test = X_test.astype(np.float32).to_numpy(copy=True)

X_train = torch.from_numpy(X_train) # train data
Y_train = torch.from_numpy(Y_train)
X_valid = torch.from_numpy(X_valid)
Y_valid = torch.from_numpy(Y_valid)
X_test = torch.from_numpy(X_test)

train_data = DataLoader(TensorDataset(X_train, Y_train), batch_size = 256, shuffle = True)
val_data = DataLoader(TensorDataset(X_valid, Y_valid), batch_size = 256, shuffle = False)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for feature, labels in train_data:
        optimizer.zero_grad()
        outputs = model(feature)#.squeeze() # 크기가 1인 불필요한 차원 제거
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for feature, labels in val_data:
            outputs = model(feature)#.squeeze()
            val_loss += criterion(outputs, labels).item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {total_loss/len(train_data):.4f}, Val Loss: {val_loss/len(val_data):.4f}, Val Accuracy: {accuracy:.2f}%')

model.eval()
with torch.no_grad():
    test_pred = model(X_test)
    test_pred_labels = (test_pred > 0.5).int().squeeze().numpy()

submission = pd.DataFrame({
    'PassengerId' : passenger_ids,
    'Transported' : test_pred_labels.astype(bool)
})

submission.to_csv('submission.csv', index=False)
print('submission.csv saved')