from matplotlib import pyplot as plt
import pandas as pd
import numpy as np


# Per-group normalization. A single norm=500 made the velocity commands
# (~50 ft/s -> 0.1) and heading (~180 deg -> 0.36) tiny next to the position
# commands (~hundreds of ft -> 0.5+), so the MSE was dominated by position and
# the net had little incentive to fit vc or psi at all. Scaling each group to
# O(1) balances them. Set all entries to 500.0 to reproduce the old behaviour.
PosNorm, VelNorm, PsiNorm = 500.0, 100.0, 180.0


# State  = [x_0 x_1 x_2 | v_0 v_1 v_2 | phi theta psi]
StateNorm = np.array([PosNorm]*3 + [VelNorm]*3 + [PsiNorm]*3)
# Cmd    = [pc_0 pc_1 pc_2 | vc_0 vc_1 vc_2 | psi]
CmdNorm   = np.array([PosNorm]*3 + [VelNorm]*3 + [PsiNorm])

DiscCol = 36
DiscRow = 8

# Valid-return gate. Beams that report 0 (no return) or beyond sensor range are
# not obstacles and must not be allowed to win the per-bin minimum.
MaxRangeFt = 400.0

for files in range(31, 32):

    History = pd.read_csv(f"LidarStateCmdPlots/History{files}.csv")
    # Drop duplicate timestamps (bad init frames) and any remaining NaN rows
    History = History.drop_duplicates(subset='time', keep='first')
    History = History.dropna()
    History = History.reset_index(drop=True) 


    #File Parsing
    #Column layout of the History CSV:
    #  0        time
    #  1:10     navstate.x_0..2, navstate.v_0..2, vehicleOutputs.phi/theta/psi
    #  10       senVLPBlock.azimuth
    #  11:27    senVLPBlock.distance_0..15
    #  27:34    outerloop.pc_0..2, outerloop.vc_0..2, outerloop.psi   <-- 7 cmds
    t = History.iloc[:, 0]
    State = History.iloc[:, 1:10]
    azimuth = History.iloc[:, 10]
    LidarFull = History.iloc[:, 11:27]
    Cmd = History.iloc[:,27:34]
    LidarDisc = History.iloc[:,34:]
    phi = State.iloc[:, 6]
    theta = State.iloc[:, 7]
    psi = State.iloc[:, 8]
    phi_rad   = np.deg2rad(phi.values).reshape(-1, 1)
    theta_rad = np.deg2rad(theta.values).reshape(-1, 1)
    psi_rad   = np.deg2rad(psi.values).reshape(-1, 1)

    #Hold each revolution's grid across the timesteps that revolution actually
    #spans. The old i*60:(i+1)*60 assumed exactly 60 samples per rotation, so
    #the grid drifted out of sync with the state after the first few cycles.
    # for i in range(len(cycleIndex) - 1):
    #     start = cycleIndex[i]
    #     stop  = cycleIndex[i+1]
    #     LidarDisc[start:stop, :] = minValDisc[i].reshape(-1)


    #Normalize State and Cmd per group, roughly to [-1, 1]
    StateN = State.values / StateNorm
    CmdN   = Cmd.values / CmdNorm

    X_dataNS = np.hstack((StateN, LidarDisc))
    Y_dataNS = CmdN
    X_dataTimeNS = np.hstack((t.values.reshape(-1, 1), X_dataNS))
    shuffle = np.random.permutation(len(X_dataNS))

    x_data = X_dataNS[shuffle]
    x_dataTime = X_dataTimeNS[shuffle]
    y_data = Y_dataNS[shuffle]

    np.save(f"VariableStorage/x_data{files}.npy", x_data)
    np.save(f"VariableStorage/x_dataTime{files}.npy", x_dataTime)
    np.save(f"VariableStorage/y_data{files}.npy", y_data)
    np.save(f"VariableStorage/t{files}.npy", t.values)
    np.save(f"VariableStorage/x_data_ordered{files}.npy", X_dataNS)
    np.save(f"VariableStorage/x_data_ordered_time{files}.npy", X_dataTimeNS)
    np.save(f"VariableStorage/y_data_ordered{files}.npy", Y_dataNS)

    print(f"File {files} done!")


#Save the norms so LidarNNTrain.py and LidarNNComparison.py cannot drift out of
#sync with whatever scaling was used here.
np.savez("VariableStorage/norms.npz", state_norm=StateNorm, cmd_norm=CmdNorm)
print("Saved norms.npz")