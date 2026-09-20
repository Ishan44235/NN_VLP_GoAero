import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


save_path = "TrainedModels/PysSmallTanh.pth"
fileNum = 20         # 20 and 21 are held out of training, so this is honest

# ---- must match LidarNNTrain.py --------------------------------------------
POS_IDX = [0, 1, 2]
VEL_IDX = [3, 4, 5]
PSI_IDX = 6
OUT_DIM = 7

# Input layout, time excluded. Must match LidarNNTrain.py.
DiscRow, DiscCol = 8, 36
I_POS = slice(0, 3)
I_VEL = slice(3, 6)
I_PSI = 8
IN_DIM = 9 + DiscRow * DiscCol
DEG2RAD = 0.017453292519943295

# Defaults, used only if the checkpoint predates these keys. Must match
# LidarNNTrain.py. Heading needs no bound: it is absolute, not a delta.
D_MAX_FT = 150.0
DV_MAX_FTS = 0.5 * 32.174 * 2.0     # A_MAX_FTS2 * HORIZON_S

_n = np.load("VariableStorage/norms.npz")
CMD_NORM = _n["cmd_norm"]
POS_NORM = float(CMD_NORM[0])
VEL_NORM = float(CMD_NORM[3])
PSI_NORM = float(CMD_NORM[6])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


class ControlNet(nn.Module):
    """Must stay identical to the class in LidarNNTrain.py or the checkpoint
    will not load. Commands are bounded deltas from the input state, so
    reachability, ground clearance, acceleration and yaw rate are structural."""

    def __init__(self, in_dim, out_dim, d_max_ft=D_MAX_FT,
                 dv_max_fts=DV_MAX_FTS, ground_sharpness=200.0):
        super().__init__()
        self.d_max = d_max_ft / POS_NORM
        self.dv_max = dv_max_fts / VEL_NORM
        self.ground_sharpness = ground_sharpness

        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim, eps=1e-6),
            nn.Linear(in_dim, 100),
            nn.Tanh(),
            nn.Linear(100, 35),
            nn.Tanh(),
        )
        self.head = nn.Sequential(nn.Linear(35, out_dim), nn.Tanh())

    def forward(self, x):
        raw = self.head(self.trunk(x))
        p_n, v_n = x[:, I_POS], x[:, I_VEL]

        pc = p_n + self.d_max * raw[:, POS_IDX]
        s = self.ground_sharpness
        pc = torch.cat([pc[:, :2], -F.softplus(-pc[:, 2:3] * s) / s], dim=1)

        vc = v_n + self.dv_max * raw[:, VEL_IDX]
        psi_c = raw[:, PSI_IDX:PSI_IDX+1]      # absolute, spans +/-180 deg
        return torch.cat([pc, vc, psi_c], dim=1)


History = pd.read_csv(f"LidarStateCmdPlots/History{fileNum}.csv")

# x_data_ordered (not ..._ordered_time): no time column, matching training
x_data = np.load(f"VariableStorage/x_data_ordered{fileNum}.npy").astype(np.float32)
y_data = np.load(f"VariableStorage/y_data_ordered{fileNum}.npy").astype(np.float32)
t = np.load(f"VariableStorage/t{fileNum}.npy")

print(x_data.shape)
print(y_data.shape)
assert y_data.shape[1] == OUT_DIM, f"expected {OUT_DIM} commands, got {y_data.shape[1]}"
assert x_data.shape[1] == IN_DIM, (
    f"expected {IN_DIM} inputs, got {x_data.shape[1]}. Time is not an input; "
    "load x_data_ordered, not x_data_ordered_time."
)

testModel = torch.load(save_path, map_location=device)

# Older checkpoints predate these keys, so fall back to the defaults above
# rather than raising KeyError.
missing = [k for k in ("d_max_ft", "dv_max_fts") if k not in testModel]
if missing:
    print(f"NOTE: checkpoint has no {missing}; using defaults "
          f"d_max={D_MAX_FT} ft, dv_max={DV_MAX_FTS:.1f} ft/s. "
          f"These MUST match what the model was trained with.")

model = ControlNet(testModel["input_dim"], testModel["output_dim"],
                   testModel.get("d_max_ft", D_MAX_FT),
                   testModel.get("dv_max_fts", DV_MAX_FTS)).to(device)
try:
    model.load_state_dict(testModel["model_state_dict"])
except RuntimeError as e:
    raise SystemExit(
        "Checkpoint does not match the current ControlNet.\n"
        "This checkpoint was saved by an older version of LidarNNTrain.py "
        "(different layer names or a different output size).\n"
        "Re-run LidarFileParse.py, then LidarNNTrain.py, then this script.\n\n"
        f"{e}"
    )
model.eval()

x_tensor = torch.tensor(x_data, dtype=torch.float32).to(device)
with torch.no_grad():
    y_pred = model(x_tensor).cpu().numpy()

# ---- error, with the heading column wrapped --------------------------------
# Without wrapping, a target of -179 deg against a prediction of +181 deg reads
# as a 360 deg miss. outerloop.psi does wrap, so this matters.
err = y_data - y_pred
err[:, PSI_IDX] = ((err[:, PSI_IDX] * PSI_NORM + 180.0) % 360.0 - 180.0) / PSI_NORM

rmseVals = np.sqrt(np.mean(err ** 2, axis=0))
overallRmse = np.sqrt(np.mean(err ** 2))
print(f"Overall RMSE (normalized): {overallRmse:.6f}")

# ---- denormalize per group so the plots and RMSEs are in physical units -----
y_pred = y_pred * CMD_NORM
y_data = y_data * CMD_NORM
err_phys = err * CMD_NORM

# The old np.clip on column 2 is gone. Ground clearance is enforced inside the
# network by the softplus in ControlNet.forward, so the raw output already
# satisfies pc_2 <= 0. If this trips, the z sign convention is wrong.
assert y_pred[:, 2].max() <= 1e-3, "pc_2 above ground violated"

print(f"\n{'='*58}")
print(f"  Position cmd RMSE : "
      f"{np.sqrt(np.mean(err_phys[:, POS_IDX]**2)):8.3f} ft")
print(f"  Velocity cmd RMSE : "
      f"{np.sqrt(np.mean(err_phys[:, VEL_IDX]**2)):8.3f} ft/s")
print(f"  Heading  cmd RMSE : "
      f"{np.sqrt(np.mean(err_phys[:, PSI_IDX]**2)):8.3f} deg")
print(f"{'='*58}")

# ---- plots, grouped, with real labels and units -----------------------------
cmd_labels = History.columns[27:].tolist()
units = ["ft"]*3 + ["ft/s"]*3 + ["deg"]

fig, axes = plt.subplots(3, 3, figsize=(15, 9))
for i in range(OUT_DIM):
    ax = axes.flat[i]
    ax.plot(t, y_data[:, i], linewidth=1.2, label="Expected")
    ax.plot(t, y_pred[:, i], "--", linewidth=1.2, label="Predicted")
    if i == PSI_IDX:
        # Overlay the actual vehicle heading so the commanded heading can be
        # read against what the aircraft was actually doing.
        ax.plot(t, x_data[:, I_PSI] * PSI_NORM, linewidth=0.9, alpha=0.6,
                color="gray", label="vehicleOutputs.psi")
    rmse_phys = np.sqrt(np.mean(err_phys[:, i]**2))
    ax.set_title(f"{cmd_labels[i]} | RMSE: {rmse_phys:.3f} {units[i]}", fontsize=9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(units[i])
    ax.grid(True)
    ax.legend(fontsize=8)

# pc vs vc coherence: is the commanded velocity pointing at the commanded point?
ax = axes.flat[7]
dp = y_data[:, POS_IDX] - x_data[:, I_POS] * POS_NORM
dv = y_pred[:, VEL_IDX]
cos_t = np.sum(dp * dv, 1) / np.maximum(np.linalg.norm(dp, axis=1) *
                                        np.linalg.norm(dv, axis=1), 1e-6)
ax.plot(t, cos_t, linewidth=1.0)
ax.axhline(1.0, color="k", linestyle=":", linewidth=0.8)
ax.set_title("cos(vc, pc - p)  1.0 = coherent", fontsize=9)
ax.set_xlabel("Time (s)"); ax.set_ylim(-1.1, 1.1); ax.grid(True)

axes.flat[8].axis("off")
plt.tight_layout()
plt.show()