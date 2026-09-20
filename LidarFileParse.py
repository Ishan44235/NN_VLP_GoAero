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

for files in range(25, 26):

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
    Cmd = History.iloc[:, 27:]
    assert State.shape[1] == 9,  f"expected 9 state cols, got {State.shape[1]}"
    assert LidarFull.shape[1] == 16, f"expected 16 beams, got {LidarFull.shape[1]}"
    assert Cmd.shape[1] == 7,    f"expected 7 command cols, got {Cmd.shape[1]}"


    phi = State.iloc[:, 6]
    theta = State.iloc[:, 7]
    psi = State.iloc[:, 8]
    phi_rad   = np.deg2rad(phi.values).reshape(-1, 1)
    theta_rad = np.deg2rad(theta.values).reshape(-1, 1)
    psi_rad   = np.deg2rad(psi.values).reshape(-1, 1)



    ###Lidar Disc.

    #Lidar Conversion to XYZ wrt Body
    planeRow = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], dtype=np.float32)
    PlaneAngles = np.tile(planeRow, (LidarFull.shape[0], 1))

    az = np.deg2rad(np.tile(azimuth.values.reshape(-1, 1) / 100.0, (1, 16)))
    el = np.deg2rad(PlaneAngles)

    #Lidar Scan unit conversions mm --> ft
    LidarFt = LidarFull.values * 0.00382

    #Mask invalid returns before any conversion
    #LidarRange is range FROM THE AIRCRAFT along each beam. This is what the
    #network needs. Invalid beams become inf so argmin can never select them.
    ValidBeam = (LidarFt > 1e-3) & (LidarFt < MaxRangeFt)
    LidarRange = np.where(ValidBeam, LidarFt, np.inf)

    #X Cords Body
    xb =  LidarFt * np.cos(el) * np.cos(az)

    #Y Cords Body
    yb =  LidarFt * np.cos(el) * np.sin(az)

    #Z Cords Body
    zb = LidarFt * np.sin(el)

    #X NED
    x = ((np.cos(psi_rad)*np.cos(theta_rad))*xb \
    + (np.cos(psi_rad)*np.sin(theta_rad)*np.sin(phi_rad) - np.sin(psi_rad)*np.cos(phi_rad))*yb \
    + (np.cos(psi_rad)*np.sin(theta_rad)*np.cos(phi_rad) + np.sin(psi_rad)*np.sin(phi_rad))*zb)
 
    #Y NED
    y = ((np.sin(psi_rad)*np.cos(theta_rad))*xb \
    + (np.sin(psi_rad)*np.sin(theta_rad)*np.sin(phi_rad) + np.cos(psi_rad)*np.cos(phi_rad))*yb \
    + (np.sin(psi_rad)*np.sin(theta_rad)*np.cos(phi_rad) - np.cos(psi_rad)*np.sin(phi_rad))*zb)

    #Z NED
    z = -((-np.sin(theta_rad))*xb \
    +   (np.cos(theta_rad)*np.sin(phi_rad))*yb \
    +   (np.cos(theta_rad)*np.cos(phi_rad))*zb)

    HeliPosx = State.iloc[:, 0].values.reshape(-1, 1)
    HeliPosy = State.iloc[:, 1].values.reshape(-1, 1)
    HeliPosz = State.iloc[:, 2].values.reshape(-1, 1)

    #Scans NED  
    CourseX = HeliPosx + x
    CourseY = HeliPosy + y
    CourseZ = HeliPosz + z

    CourseZ[CourseZ > 0] = 0

    #CourseX/Y/Z are absolute NED positions of each hit, used only for plotting.
    #They are NOT a range: sqrt(CourseX^2+CourseY^2+CourseZ^2) is the distance
    #from the NED world origin to the hit point, which is what the old
    #LidarMagnitudes computed. The obstacle range is LidarRange, above.
    LidarScan = np.hstack((CourseX, CourseY, CourseZ))
    LidarMagnitudes = LidarRange

    cycles = 0
    cycleIndex = []
    az_deg = azimuth.values / 100.0

    #Calc num of rotations of lidar and time index
    for i in range(azimuth.size - 1):
        if (azimuth[i] > azimuth[i+1]):
            cycleIndex.append(i)
            cycles += 1


    #Lidar Grid Layout
    #planeRow lists beams in VLP-16 FIRING order, which interleaves elevation
    #(-15, +1, -13, +3, ...). Pairing raw indices (2k, 2k+1) put -15 deg with
    #+1 deg in row 0, so every row spanned 16 deg and all 8 rows overlapped.
    #Sort by elevation angle first so each row is an actual elevation band.
    beam_order = np.argsort(planeRow)
    elev_bands = [(beam_order[2*k], beam_order[2*k+1]) for k in range(DiscRow)]

    #Azimuth bin edges 0-360 in 10 deg steps
    az_bin_edges = np.linspace(0, 360, DiscCol + 1)

    #Store row and beam index of minimum during discretization
    minValDisc  = np.zeros((cycles, DiscRow, DiscCol))
    minRowDisc  = np.zeros((cycles, DiscRow, DiscCol), dtype=int)
    minBeamDisc = np.zeros((cycles, DiscRow, DiscCol), dtype=int)
    points = 0
    for i in range(len(cycleIndex) - 1):
        beginning = cycleIndex[i]
        ending    = cycleIndex[i+1]

        cycle_az  = az_deg[beginning:ending]
        cycle_mag = LidarMagnitudes[beginning:ending, :]

        for j in range(DiscCol):
            in_bin = np.where((cycle_az >= az_bin_edges[j]) & (cycle_az < az_bin_edges[j+1]))[0]

            if len(in_bin) == 0:
                continue

            for k in range(DiscRow):
                b0, b1 = elev_bands[k]

                beams   = cycle_mag[in_bin, :][:, [b0, b1]]
                if not np.isfinite(beams).any():
                    continue          # no valid return in this cell, leave as 0
                min_idx = np.unravel_index(np.argmin(beams), beams.shape)

                minValDisc[i, k, j]  = beams[min_idx]
                minRowDisc[i, k, j]  = beginning + in_bin[min_idx[0]]
                minBeamDisc[i, k, j] = [b0, b1][min_idx[1]]
                points+=1

    print(f"File {files} - DiscGrid shape: {minValDisc.shape}, Points: {points}")

    #3D plot showing discretized lidar scans in NED cords (ft)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    #Vectorized lookup of NED coords using stored indices
    #Exclude: 0 (no return), very large values (beyond sensor range), and ground hits
    MaxRangeFt = 30.0
    valid = (minValDisc > 1) & (minValDisc < MaxRangeFt)

    rows  = minRowDisc[valid]
    beams = minBeamDisc[valid]

    xs = CourseX[rows, beams]
    ys = CourseY[rows, beams]
    zs = CourseZ[rows, beams]

    #Filter to show only points above ground (zs < 0 in NED, where down is positive)
    above_ground = zs.flatten() < 0
    xs = xs[above_ground]
    ys = ys[above_ground]
    zs = zs[above_ground]

    ax.scatter(xs[::4], ys[::4], zs[::4], c='g', s=0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=180, azim=-45)
    plt.title(f"File {files}")
    plt.show()


    #ReSize Lidar Grid
    NumGrid = DiscRow*DiscCol
    LidarDisc = np.zeros((t.shape[0], NumGrid))

    #Hold each revolution's grid across the timesteps that revolution actually
    #spans. The old i*60:(i+1)*60 assumed exactly 60 samples per rotation, so
    #the grid drifted out of sync with the state after the first few cycles.
    for i in range(len(cycleIndex) - 1):
        start = cycleIndex[i]
        stop  = cycleIndex[i+1]
        LidarDisc[start:stop, :] = minValDisc[i].reshape(-1)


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