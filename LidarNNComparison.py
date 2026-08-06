import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


save_path = "LidarNN/TrainedModels/LargeTanh.pth"
fileNum = 21
norm = 500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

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
            nn.Linear(in_dim, 300),
            nn.Tanh(),
            nn.Linear(300, 150),
            nn.Tanh(),
            nn.Linear(150, 50),
            nn.Tanh(),
            nn.Linear(50, 35),
            nn.Tanh(),
            nn.Linear(35, out_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)

History = pd.read_csv(f"LidarNN/LidarStateCmdPlots/History{fileNum}.csv")

x_data = np.load(f"LidarNN/VariableStorage/x_data_ordered{fileNum}.npy")
y_data = np.load(f"LidarNN/VariableStorage/y_data_ordered{fileNum}.npy")
t = np.load(f"LidarNN/VariableStorage/t{fileNum}.npy")

print(x_data.shape)
print(y_data.shape)


testModel = torch.load(save_path, map_location=device)

input_dim = testModel["input_dim"]
output_dim = testModel["output_dim"]

model = ControlNet(input_dim, output_dim).to(device)
model.load_state_dict(testModel["model_state_dict"])
model.eval()


x_tensor = torch.tensor(x_data, dtype=torch.float32).to(device)

with torch.no_grad():
    y_pred = model(x_tensor).cpu().numpy()
    # RMSE for each actuator/control column
rmseVals = np.sqrt(np.mean((y_data - y_pred) ** 2, axis=0))

#overall RMSE across all outputs
overallRmse = np.sqrt(np.mean((y_data - y_pred) ** 2))
print(f"Overall RMSE: {overallRmse:.6f}")

y_pred = y_pred*norm
y_data= y_data*norm
y_pred[:, 2] = np.clip(y_pred[:, 2], None, 0)

cmd_labels = History.columns[27:].tolist()

for i in range(y_data.shape[1]):
    plt.figure()
    plt.plot(t, y_data[:, i], linewidth=1.2, label="Expected")
    plt.plot(t, y_pred[:, i], "--", linewidth=1.2, label="Predicted")
    plt.title(f"{cmd_labels[i]} | RMSE: {rmseVals[i]:.6f}")
    plt.xlabel("Time (s)")
    plt.ylabel("Control")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

plt.show()