# Eye-in-Hand Calibration for robotic arm

We are doing an eye-in-hand calibration for xArm6 robotic
arm with camera mounted on its end effectors so that it can
localize and pick up objects (specifically, plates).

## Current progress

- [x] Camera setup and configuration
- [x] Camera intrinsic calibration
- [x] Eye-in-hand calibration data collection script
- [x] Eye-in-hand transformation estimation script
- [ ] Calibration validation
- [ ] Object localization tests
- [ ] Robotic arm moving object tests

## Hardware setup

- UFACTORY xArm6 robotic arm
- USB UVC camera mounted on the end effector
- ChArUco calibration board fixed on the table

## Software setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy scipy opencv-contrib-python xarm-python-sdk
```

The current camera setup uses the AVFoundation backend on macOS,
and [uvc-util](https://github.com/jtfrey/uvc-util)
need to be installed to modify and verify camera parameters.

## Process

1. **Camera intrinsic calibration**
   - Calibrate the camera and save the camera matrix (`K`) and
     distortion coefficients (`D`) in `camera_intrinsics.npz`.
   - Make sure not to change camera settings at all in future steps.

2. **Data collection**
   - Camera mounted on the robot's end effector and ChArUco board
     fixed on the table.
   - Choose the robotic arm's base pose in `capture_poses.py` and 25
     relative pose offsets in `poses.json`.
   - Run `capture_poses.py` to move the xArm to 25 poses.
   - At each pose, the script saves:
     - Actual robot TCP pose (`T_gripper2base`)
     - Camera image
     - Detected ChArUco board pose (`T_target2cam`)
     - Detection quality metrics
   - The collected data is saved in `./data/`.

3. **Eye-in-hand calibration**
   - Run `eye_in_hand_calibration.py`.
   - Use OpenCV's `cv2.calibrateHandEye()` with the collected pose pairs
     to compute the rigid transformation from the camera to the end effector.
   - Save the resulting transformation matrix as `T_cam2gripper.npy`.
