import json
import cv2
import numpy as np

with open("data/poses.json", "r") as f:
    records = json.load(f)

R_gripper2base = []
t_gripper2base = []

R_target2cam = []
t_target2cam = []

for record in records:

    T_robot = np.array(record["T_gripper2base"])
    T_board = np.array(record["T_target2cam"])

    R_gripper2base.append(T_robot[:3, :3])
    t_gripper2base.append(T_robot[:3, 3:4])

    R_target2cam.append(T_board[:3, :3])
    t_target2cam.append(T_board[:3, 3:4])


R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
    R_gripper2base,
    t_gripper2base,
    R_target2cam,
    t_target2cam,
    method=cv2.CALIB_HAND_EYE_TSAI,
)

T_cam2gripper = np.eye(4)
T_cam2gripper[:3, :3] = R_cam2gripper
T_cam2gripper[:3, 3] = t_cam2gripper.reshape(3)

np.save("T_cam2gripper.npy", T_cam2gripper)

print(T_cam2gripper)
