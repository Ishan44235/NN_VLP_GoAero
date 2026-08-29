import math

from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

save_path = "TrainedModels/TimeSmallTanh.pth"
fileNum = 0

max_epochs = 100
batch_size = 256
learning_rate = 1e-3
grad_clip = 1.0
train_split = 0.7
val_split = 0.15
test_split = 0.15
random_seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# Import Necessary Files
numOfFiles = 21

x = []
y = []

print("Forming Data")

for files in range(1, numOfFiles):
    x.append(np.load(f"VariableStorage/x_dataTime{files}.npy"))
    y.append(np.load(f"VariableStorage/y_data{files}.npy"))

x_dataNS = np.vstack((x))
y_dataNS = np.vstack((y))

shuffle = np.random.permutation(len(x_dataNS))

x_data = x_dataNS[shuffle]
y_data = y_dataNS[shuffle]

print("Data Formed")
print(f"X Data Shape: {x_data.shape}")
print(f"Y Data Shape: {y_data.shape}")


x_tensor = torch.tensor(x_data, dtype=torch.float32)
y_tensor = torch.tensor(y_data, dtype=torch.float32)

dataset = TensorDataset(x_tensor, y_tensor)

num_samples = len(dataset)
num_val   = int(val_split * num_samples)
num_test  = int(test_split * num_samples)
num_train = num_samples - num_val - num_test

print(f"Split -> Train: {num_train} | Val: {num_val} | Test: {num_test}")

generator = torch.Generator().manual_seed(random_seed)
train_dataset, val_dataset, test_dataset = random_split(
    dataset, [num_train, num_val, num_test], generator=generator
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  pin_memory=torch.cuda.is_available())
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, pin_memory=torch.cuda.is_available())
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, pin_memory=torch.cuda.is_available())

input_dim  = x_data.shape[1]
output_dim = y_data.shape[1]


maxPos = max(x_data[:,0])
maxVel = max(x_data[:,3])
maxPsi = max(x_data[:,6])

for i in range(2):
    tempVelMax = max(x_data[:,i+2]) 
    tempPosMax = max(x_data[:,i]) 
    if  tempVelMax >= maxVel:
        maxVel = tempVelMax
    if  tempPosMax >= maxVel:
        maxVel =  tempPosMax
    

class ControlNet(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        # self.net = nn.Sequential(
        #     nn.LayerNorm(in_dim, eps=1e-6),
        #     nn.Linear(in_dim, 600),
        #     nn.Tanh(),
        #     nn.Linear(600, 300),
        #     nn.Tanh(),
        #     nn.Linear(300, 150),
        #     nn.Tanh(),
        #     nn.Linear(150, 75),
        #     nn.Tanh(),
        #     nn.Linear(75, 35),
        #     nn.Tanh(),
        #     nn.Linear(35, out_dim),
        #     nn.Tanh()
        # )
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim, eps=1e-6),
            nn.Linear(in_dim, 100),
            nn.Tanh(),
            nn.Linear(100, 35),
            nn.Tanh(),
            nn.Linear(35, out_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


model = ControlNet(input_dim, output_dim).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


def rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2))

best_val_rmse = float("inf")

for epoch in range(max_epochs):
    model.train()
    train_loss_sum = 0.0
    train_rmse_sum = 0.0
    train_batches  = 0

    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        train_loss_sum += loss.item()
        train_rmse_sum += rmse(pred.detach(), yb).item()
        train_batches  += 1

    avg_train_loss = train_loss_sum / max(train_batches, 1)
    avg_train_rmse = train_rmse_sum / max(train_batches, 1)

    model.eval()
    val_loss_sum = 0.0
    val_rmse_sum = 0.0
    val_batches  = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            pred = model(xb)
            loss = criterion(pred, yb)

            val_loss_sum += loss.item()
            val_rmse_sum += rmse(pred, yb).item()
            val_batches  += 1

    avg_val_loss = val_loss_sum / max(val_batches, 1)
    avg_val_rmse = val_rmse_sum / max(val_batches, 1)

    print(
        f"Epoch [{epoch+1}/{max_epochs}] "
        f"Train Loss: {avg_train_loss:.6f} "
        f"Train RMSE: {avg_train_rmse:.6f} "
        f"Val Loss: {avg_val_loss:.6f} "
        f"Val RMSE: {avg_val_rmse:.6f}"
    )

    if avg_val_rmse < best_val_rmse:
        best_val_rmse = avg_val_rmse
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "output_dim": output_dim
        }, save_path)
        print(f"  --> Saved best model (Val RMSE: {best_val_rmse:.6f})")



def physLoss():
    loss = 0
    
    return loss

print("Saved model to:", save_path)

print("\nLoading best checkpoint for final test evaluation...")
checkpoint = torch.load(save_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

test_loss_sum = 0.0
test_rmse_sum = 0.0
test_batches  = 0

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        pred = model(xb)
        loss = criterion(pred, yb)

        test_loss_sum += loss.item()
        test_rmse_sum += rmse(pred, yb).item()
        test_batches  += 1

avg_test_loss = test_loss_sum / max(test_batches, 1)
avg_test_rmse = test_rmse_sum / max(test_batches, 1)

print(f"\n{'='*55}")
print(f"  Best Val RMSE  : {best_val_rmse:.6f}")
print(f"  Test RMSE      : {avg_test_rmse:.6f}  <-- honest generalization estimate")
print(f"  Test MSE Loss  : {avg_test_loss:.6f}")
print(f"{'='*55}")