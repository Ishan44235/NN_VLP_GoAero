import pandas as pd, numpy as np
H = pd.read_csv("LidarStateCmdPlots/History20.csv")
veh = H["vehicleOutputs.psi"].values
cmd = H["outerloop.psi"].values

d = (np.rad2deg(cmd) - veh + 180) % 360 - 180
print(f"outerloop.psi as deg : {np.rad2deg(cmd).min():.1f} to {np.rad2deg(cmd).max():.1f}")
print(f"mean |cmd - actual|  : {np.abs(d).mean():.2f} deg")
print(f"max  |cmd - actual|  : {np.abs(d).max():.2f} deg")