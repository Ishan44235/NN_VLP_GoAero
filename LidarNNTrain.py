import math

from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split

save_path = "TrainedModels/C++Test.pth"
fileNum = 0

max_epochs = 100
batch_size = 256
learning_rate = 1e-3
grad_clip = 1.0
train_split = 0.7
val_split = 0.15
test_split = 0.15
random_seed = 42

# ----------------------------- physics config -------------------------------
# Output layout, from the History CSV header:
#   0:3  outerloop.pc_0..2   position command (NED)
#   3:6  outerloop.vc_0..2   velocity command
#   6    outerloop.psi       heading command
POS_IDX = [0, 1, 2]
VEL_IDX = [3, 4, 5]
PSI_IDX = 6
OUT_DIM = 7

DiscRow, DiscCol = 8, 36

# Input layout. Time is NOT an input: LidarFileParse.py saves x_data{n}.npy
# (shuffled) and x_data_ordered{n}.npy (ordered) WITHOUT the time column, so we
# load those rather than x_dataTime{n}.npy. Absolute time would let the net
# learn cmd(t) and bypass the LiDAR entirely.
#   0:3   navstate.x_0..2      position
#   3:6   navstate.v_0..2      velocity
#   6:9   phi, theta, psi      attitude
#   9:    LiDAR grid, DiscRow*DiscCol
I_POS = slice(0, 3)
I_VEL = slice(3, 6)
I_EUL = slice(6, 9)
I_PSI = 8
I_LIDAR = slice(9, None)
IN_DIM = 9 + DiscRow * DiscCol

# Norms are loaded from norms.npz so they cannot drift from LidarFileParse.py
_n = np.load("VariableStorage/norms.npz")
STATE_NORM = torch.tensor(_n["state_norm"], dtype=torch.float32)
CMD_NORM   = torch.tensor(_n["cmd_norm"],   dtype=torch.float32)
POS_NORM = float(_n["cmd_norm"][0])
VEL_NORM = float(_n["cmd_norm"][3])
PSI_NORM = float(_n["cmd_norm"][6])

HORIZON_S = 2.0                 # outer-loop guidance horizon
A_MAX_FTS2 = 0.5 * 32.174       # achievable acceleration
YAW_RATE_MAX_DPS = 45.0

# Structural bounds. run check_geometry() -- it prints the values actually
# present in your data and warns if these are too tight to represent them.
D_MAX_FT = 150.0                        # |pc - p|
DV_MAX_FTS = A_MAX_FTS2 * HORIZON_S     # |vc - v|, i.e. accel limit, structural
DPSI_MAX_DEG = YAW_RATE_MAX_DPS * HORIZON_S   # |psi_c - psi|, yaw rate, structural

# Soft weights. accel/yawrate are absent because they are now STRUCTURAL.
W_ALIGN, W_SPEED, W_BARRIER, W_CRAB = 0.10, 0.05, 0.20, 0.0
V_MAX_FTS = 100.0
ALIGN_TOL = 0.10                # cos slack before the alignment term bites
ALIGN_MIN_FT = 5.0              # gate: ignore alignment on tiny commands
CRAB_MIN_FTS = 20.0             # gate: only align heading above this speed
SAFETY_MARGIN_FT = 25.0
MAX_VALID_RANGE_FT = 400.0
PHYS_WARMUP_EPOCHS = 10

SENSOR_Z_UP = True

DEG2RAD = 0.017453292519943295

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# Import Necessary Files
# Files 20 and 21 are held out entirely so LidarNNComparison.py evaluates on
# data the model has never seen. Previously file 19 was both trained on and
# plotted, so those comparison plots were not a generalization result.
numOfFiles = 32

x = []
y = []

print("Forming Data")

for files in range(31, numOfFiles):
    x.append(np.load(f"VariableStorage/x_data{files}.npy"))
    y.append(np.load(f"VariableStorage/y_data{files}.npy"))

# files = 31
# x.append(np.load(f"VariableStorage/x_data{files}.npy"))
# y.append(np.load(f"VariableStorage/y_data{files}.npy"))

x_dataNS = np.vstack((x)).astype(np.float32)
y_dataNS = np.vstack((y)).astype(np.float32)

assert x_dataNS.shape[1] == IN_DIM, (
    f"expected {IN_DIM} inputs (9 state + {DiscRow*DiscCol} LiDAR), got "
    f"{x_dataNS.shape[1]}. Loading x_dataTime by mistake would add a time column."
)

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
assert output_dim == OUT_DIM, (
    f"expected {OUT_DIM} commands (pc_0..2, vc_0..2, psi), got {output_dim}. "
    "Re-run LidarFileParse.py against the current History CSVs."
)


def euler_to_R(eul_rad):
    """Body -> NED rotation. Same convention as LidarFileParse.py."""
    phi, theta, psi = eul_rad[:, 0], eul_rad[:, 1], eul_rad[:, 2]
    cphi, sphi = torch.cos(phi), torch.sin(phi)
    cth,  sth  = torch.cos(theta), torch.sin(theta)
    cpsi, spsi = torch.cos(psi), torch.sin(psi)
    r0 = torch.stack([cpsi*cth, cpsi*sth*sphi - spsi*cphi, cpsi*sth*cphi + spsi*sphi], -1)
    r1 = torch.stack([spsi*cth, spsi*sth*sphi + cpsi*cphi, spsi*sth*cphi - cpsi*sphi], -1)
    r2 = torch.stack([-sth,     cth*sphi,                  cth*cphi], -1)
    return torch.stack([r0, r1, r2], -2)


def bin_directions(disc_row=DiscRow, disc_col=DiscCol, sensor_z_up=SENSOR_Z_UP):
    """Unit vector for each grid cell, in the sensor frame.

    Same spherical convention and the same flattening order as
    LidarFileParse.py (index = row*DiscCol + col). Requires the sorted
    elev_bands fix, otherwise the rows carry no elevation information.
    """
    plane = np.array([-15, 1, -13, 3, -11, 5, -9, 7,
                      -7, 9, -5, 11, -3, 13, -1, 15], dtype=np.float64)
    ordered = np.sort(plane)
    el_c = np.array([ordered[2*k:2*k+2].mean() for k in range(disc_row)])
    az_c = (np.arange(disc_col) + 0.5) * (360.0 / disc_col)

    el = np.deg2rad(el_c)[:, None] * np.ones((1, disc_col))
    az = np.deg2rad(az_c)[None, :] * np.ones((disc_row, 1))
    dz = np.sin(el) if sensor_z_up else -np.sin(el)
    d = np.stack([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), dz], -1)
    d = d.reshape(disc_row*disc_col, 3)
    return torch.tensor(d / np.linalg.norm(d, axis=1, keepdims=True), dtype=torch.float32)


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
    """Physics-informed guidance head, 7 outputs.

    Every command group is a BOUNDED DELTA from the state that was fed in:
        pc    = p   + d_max    * tanh(.)      reachable waypoint
        vc    = v   + dv_max   * tanh(.)      dv_max = a_max * T, so the
                                              acceleration limit is STRUCTURAL
        psi_c = psi + dpsi_max * tanh(.)      dpsi_max = yaw_rate_max * T, so
                                              the yaw rate limit is STRUCTURAL
        pc_2 <= 0                             ground clearance, STRUCTURAL

    The old head emitted absolute normalized values straight out of a tanh, so
    nothing stopped a waypoint 900 ft away, a 300 ft/s velocity command, or a
    waypoint underground. Those four constraints now cannot be violated at any
    point in training or inference, which is why they need no loss terms.
    """

    def __init__(self, in_dim, out_dim=OUT_DIM,
                 d_max_ft=D_MAX_FT, dv_max_fts=DV_MAX_FTS,
                 dpsi_max_deg=DPSI_MAX_DEG, ground_sharpness=200.0):
        super().__init__()
        assert out_dim == OUT_DIM, f"expected {OUT_DIM} outputs, got {out_dim}"
        self.d_max = d_max_ft / POS_NORM
        self.dv_max = dv_max_fts / VEL_NORM
        self.dpsi_max = dpsi_max_deg / PSI_NORM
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

        p_n   = x[:, I_POS]              # position, normalized by POS_NORM
        v_n   = x[:, I_VEL]              # velocity, normalized by VEL_NORM
        psi_n = x[:, I_PSI:I_PSI+1]      # heading,  normalized by PSI_NORM

        pc = p_n + self.d_max * raw[:, POS_IDX]
        # NED z positive down, so above ground means pc_2 <= 0.
        # -softplus(-u*s)/s is a smooth, differentiable min(u, 0).
        s = self.ground_sharpness
        pc = torch.cat([pc[:, :2], -F.softplus(-pc[:, 2:3] * s) / s], dim=1)

        vc = v_n + self.dv_max * raw[:, VEL_IDX]
        psi_c = psi_n + self.dpsi_max * raw[:, PSI_IDX:PSI_IDX+1]

        return torch.cat([pc, vc, psi_c], dim=1)


def command_mse(pred, target):
    """MSE with angular wrapping on the heading column.

    Without this a target of -179 deg against a prediction of +181 deg reads as
    a 360 deg error. Worth re-checking your old baseline number: outerloop.psi
    does wrap, so the previously reported RMSE included that artifact.
    """
    err = pred - target
    d = (err[:, PSI_IDX] * PSI_NORM + 180.0) % 360.0 - 180.0
    err = torch.cat([err[:, :PSI_IDX], (d / PSI_NORM).unsqueeze(1)], dim=1)
    return torch.mean(err ** 2)


def group_rmse(pred, target):
    """RMSE per command group, in PHYSICAL units (ft, ft/s, deg)."""
    e = (pred - target).detach()
    dpsi = (e[:, PSI_IDX] * PSI_NORM + 180.0) % 360.0 - 180.0
    return {
        "pc_ft":   torch.sqrt(torch.mean((e[:, POS_IDX] * POS_NORM) ** 2)).item(),
        "vc_fts":  torch.sqrt(torch.mean((e[:, VEL_IDX] * VEL_NORM) ** 2)).item(),
        "psi_deg": torch.sqrt(torch.mean(dpsi ** 2)).item(),
    }


class PhysicsConstraints(nn.Module):
    """Checks the 7 commands against each other and against the state fed in.

    align    THE KEY TERM, and only possible because the net emits both pc and
             vc. The commanded velocity must point toward the commanded
             waypoint: vc should be parallel to (pc - p). Penalizes the cosine
             misalignment. No external model needed, and it forces the two
             output groups to describe one coherent maneuver instead of drifting
             into two independent regressions.
    speed    |vc| within the flight envelope. Soft, because vc is bounded
             relative to v rather than absolutely.
    barrier  neither the commanded waypoint nor the position implied by flying
             vc for one horizon may reach past the nearest LiDAR return in that
             direction. Uses a soft angular kernel over all 288 cells rather
             than a hard bin lookup, so gradients reach the commanded DIRECTION
             and not just its magnitude -- that is what lets it teach steering
             rather than only braking.
    crab     optional: heading command aligned with commanded ground track above
             a speed gate. Off by default (W_CRAB=0) since a mission may
             legitimately command crabbed flight.

    Acceleration and yaw rate are NOT here. They are enforced structurally by
    ControlNet, so they are reported as diagnostics only.
    """

    def __init__(self, kernel_tau=0.02, range_tau_ft=40.0):
        super().__init__()
        self.kernel_tau = kernel_tau
        self.range_tau = range_tau_ft
        self.register_buffer("bin_dirs", bin_directions())

    # commanded displacement toward the waypoint, ft, NED
    def _dp(self, x, cmd):
        return (cmd[:, POS_IDX] - x[:, I_POS]) * POS_NORM

    # displacement implied by holding vc for one horizon, ft, NED
    def _dv(self, cmd):
        return cmd[:, VEL_IDX] * VEL_NORM * HORIZON_S

    def _align(self, dp, dv):
        n1, n2 = dp.norm(dim=1), dv.norm(dim=1)
        cos = (dp * dv).sum(1) / (n1 * n2).clamp_min(1e-6)
        gate = ((n1 > ALIGN_MIN_FT) & (n2 > ALIGN_MIN_FT)).float()
        return torch.mean(gate * F.relu(1.0 - cos - ALIGN_TOL) ** 2)

    def _speed(self, cmd):
        sp = (cmd[:, VEL_IDX] * VEL_NORM).norm(dim=1)
        return torch.mean((F.relu(sp - V_MAX_FTS) / V_MAX_FTS) ** 2)

    def _crab(self, x, cmd):
        v = cmd[:, VEL_IDX] * VEL_NORM
        track = torch.atan2(v[:, 1], v[:, 0]) / DEG2RAD
        d = (cmd[:, PSI_IDX] * PSI_NORM - track + 180.0) % 360.0 - 180.0
        gate = (v[:, :2].norm(dim=1) > CRAB_MIN_FTS).float()
        return torch.mean(gate * (d / 180.0) ** 2)

    def _barrier_one(self, x, disp, rng, valid, R):
        dist = disp.norm(dim=1, keepdim=True)
        u = torch.bmm(R.transpose(1, 2), disp.unsqueeze(-1)).squeeze(-1)
        u = u / dist.clamp_min(1e-6)

        logits = (u @ self.bin_dirs.t() - 1.0)/self.kernel_tau - rng/self.range_tau
        logits = logits.masked_fill(~valid, -1e9)
        r_eff = (torch.softmax(logits, dim=1) * rng).sum(dim=1, keepdim=True)
        r_eff = torch.where(valid.any(dim=1, keepdim=True), r_eff,
                            torch.full_like(r_eff, 1e6))
        return F.relu(dist + SAFETY_MARGIN_FT - r_eff) / POS_NORM

    def _barrier(self, x, dp, dv):
        rng = x[:, I_LIDAR]
        valid = (rng > 1e-3) & (rng < MAX_VALID_RANGE_FT)   # 0 means no return
        R = euler_to_R(x[:, I_EUL] * PSI_NORM * DEG2RAD)    # body -> NED
        vp = self._barrier_one(x, dp, rng, valid, R)
        vv = self._barrier_one(x, dv, rng, valid, R)
        return torch.mean(torch.maximum(vp, vv) ** 2)

    # diagnostics for the two structurally enforced limits
    @torch.no_grad()
    def _diagnostics(self, x, cmd):
        a = (cmd[:, VEL_IDX] * VEL_NORM - x[:, I_VEL] * VEL_NORM).norm(dim=1) / HORIZON_S
        d = (cmd[:, PSI_IDX] * PSI_NORM - x[:, I_PSI] * PSI_NORM + 180.0) % 360.0 - 180.0
        return {"accel_pk": a.max(), "yawrate_pk": (d.abs()/HORIZON_S).max()}

    def forward(self, x, cmd, scale=1.0):
        dp, dv = self._dp(x, cmd), self._dv(cmd)
        parts = {"align":   self._align(dp, dv),
                 "speed":   self._speed(cmd),
                 "barrier": self._barrier(x, dp, dv),
                 "crab":    self._crab(x, cmd)}
        total = scale * (W_ALIGN*parts["align"] + W_SPEED*parts["speed"]
                         + W_BARRIER*parts["barrier"] + W_CRAB*parts["crab"])
        out = {k: v.detach() for k, v in parts.items()}
        out.update(self._diagnostics(x, cmd))
        return total, out


@torch.no_grad()
def check_geometry(constraints, path_x, path_y, path_t):
    """Evaluate the constraints on the GROUND TRUTH commands, and report the
    deltas actually present in the data.

    Two things to read here:

    1. STRUCTURAL BOUNDS. If a measured max exceeds its configured bound, the
       head physically cannot represent that command and you have put a floor
       under your error. Raise the bound.
    2. RESIDUALS. The recorded commands came from an outer loop that flew
       without crashing, so these should be near zero. Large values mean a
       CONVENTION is wrong -- SENSOR_Z_UP, the NED z direction, or the column
       layout -- not that the limits are too tight.
    """
    xs = torch.tensor(np.load(path_x), dtype=torch.float32)
    ys = torch.tensor(np.load(path_y), dtype=torch.float32)
    # Time is no longer an input column, so read it from t{n}.npy for this check
    t  = torch.tensor(np.load(path_t), dtype=torch.float32)

    # is navstate.v in NED? finite-difference the position and compare
    dt = (t[1:] - t[:-1]).clamp_min(1e-6)
    pdot = (xs[1:, I_POS] - xs[:-1, I_POS]) * POS_NORM / dt.unsqueeze(1)
    r_ned = (pdot - xs[:-1, I_VEL] * VEL_NORM).abs().mean().item()
    print(f"  |pdot - v| assuming NED    : {r_ned:8.3f} ft/s"
          f"   (large -> v is body-frame, tell me and I will rotate it)")

    dpos = ((ys[:, POS_IDX] - xs[:, I_POS]) * POS_NORM).norm(dim=1)
    dvel = ((ys[:, VEL_IDX] - xs[:, I_VEL]) * VEL_NORM).norm(dim=1)
    dpsi = (((ys[:, PSI_IDX] - xs[:, I_PSI]) * PSI_NORM + 180.0) % 360.0 - 180.0).abs()

    for name, meas, bound, unit in [("|pc - p|", dpos, D_MAX_FT, "ft"),
                                    ("|vc - v|", dvel, DV_MAX_FTS, "ft/s"),
                                    ("|psic-psi|", dpsi, DPSI_MAX_DEG, "deg")]:
        flag = "   <-- RAISE THE BOUND" if meas.max() > bound else ""
        print(f"  {name:<11} mean {meas.mean():8.2f}  max {meas.max():8.2f} {unit}"
              f"   bound {bound:.1f}{flag}")

    _, parts = constraints(xs, ys)
    for k in ("align", "speed", "barrier", "crab"):
        flag = "   <-- CHECK CONVENTIONS" if parts[k].item() > 1e-3 else ""
        print(f"  residual/{k:<8}         : {parts[k].item():10.6f}{flag}")


model = ControlNet(input_dim, output_dim).to(device)
constraints = PhysicsConstraints().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Sanity-check the frame conventions BEFORE training on them.
print("\n=== ground-truth constraint check (file 1) ===")
check_geometry(constraints.cpu(),
               "VariableStorage/x_data_ordered1.npy",
               "VariableStorage/y_data_ordered1.npy",
               "VariableStorage/t1.npy")
constraints = constraints.to(device)
print("=" * 47 + "\n")


def rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2))

best_val_rmse = float("inf")

for epoch in range(max_epochs):
    # Ramp the physics terms in. Applying them at full weight from a random
    # init just fights the data loss while the net is still noise.
    phys_scale = min(1.0, (epoch + 1) / max(PHYS_WARMUP_EPOCHS, 1))

    model.train()
    train_loss_sum = 0.0
    train_rmse_sum = 0.0
    train_batches  = 0
    phys_sum = {}
    grp_sum  = {}

    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad()
        pred = model(xb)
        data_loss = command_mse(pred, yb)
        phys_loss, parts = constraints(xb, pred, scale=phys_scale)
        loss = data_loss + phys_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        train_loss_sum += data_loss.item()
        train_rmse_sum += torch.sqrt(data_loss.detach()).item()
        train_batches  += 1
        for k, v in parts.items():
            phys_sum[k] = phys_sum.get(k, 0.0) + v.item()
        for k, v in group_rmse(pred, yb).items():
            grp_sum[k] = grp_sum.get(k, 0.0) + v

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
            loss = command_mse(pred, yb)

            val_loss_sum += loss.item()
            val_rmse_sum += torch.sqrt(loss).item()
            val_batches  += 1

    avg_val_loss = val_loss_sum / max(val_batches, 1)
    avg_val_rmse = val_rmse_sum / max(val_batches, 1)

    nb = max(train_batches, 1)
    phys_str = " ".join(f"{k}:{phys_sum[k]/nb:.4f}" for k in sorted(phys_sum))
    grp_str  = " ".join(f"{k}:{grp_sum[k]/nb:.2f}" for k in sorted(grp_sum))

    print(
        f"Epoch [{epoch+1}/{max_epochs}] "
        f"Train Loss: {avg_train_loss:.6f} "
        f"Train RMSE: {avg_train_rmse:.6f} "
        f"Val Loss: {avg_val_loss:.6f} "
        f"Val RMSE: {avg_val_rmse:.6f} "
        f"| {grp_str} | lam:{phys_scale:.2f} {phys_str}"
    )

    if avg_val_rmse < best_val_rmse:
        best_val_rmse = avg_val_rmse
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "output_dim": output_dim,
            "d_max_ft": D_MAX_FT,
            "dv_max_fts": DV_MAX_FTS,
            "dpsi_max_deg": DPSI_MAX_DEG,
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
test_phys     = {}
test_grp      = {}

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        pred = model(xb)
        loss = command_mse(pred, yb)
        _, parts = constraints(xb, pred)

        test_loss_sum += loss.item()
        test_rmse_sum += torch.sqrt(loss).item()
        test_batches  += 1
        for k, v in parts.items():
            test_phys[k] = test_phys.get(k, 0.0) + v.item()
        for k, v in group_rmse(pred, yb).items():
            test_grp[k] = test_grp.get(k, 0.0) + v

avg_test_loss = test_loss_sum / max(test_batches, 1)
avg_test_rmse = test_rmse_sum / max(test_batches, 1)

print(f"\n{'='*55}")
print(f"  Best Val RMSE  : {best_val_rmse:.6f}")
print(f"  Test RMSE      : {avg_test_rmse:.6f}  <-- honest generalization estimate")
print(f"  Test MSE Loss  : {avg_test_loss:.6f}")
for k in sorted(test_grp):
    print(f"  RMSE {k:<9}: {test_grp[k]/max(test_batches,1):.4f}")
for k in sorted(test_phys):
    print(f"  residual/{k:<7}: {test_phys[k]/max(test_batches,1):.6f}")
print(f"{'='*55}")