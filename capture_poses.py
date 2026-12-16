import time
import json
import subprocess
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from xarm.wrapper import XArmAPI

# base pose: [x, y, z, roll, pitch, yaw] (mm, degrees).
BASE_POSE = [350, 0, 300, 180, 0, 0]
# relative poses
POSES_PATH = Path("./poses.json")


# Robot settings
ROBOT_IP = ""

ROBOT_SPEED = 20  # mm/s
ROBOT_ACC = 100  # mm/s²
SETTLE_TIME = 1.0  # seconds

OUTPUT_DIR = Path("./data")

# ChArUco board settings
SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH = 40  # mm
MARKER_LENGTH = 40  # mm
ARUCO_DICT = "DICT_4X4_50"

# Camera settings
CAMERA_INDEX = 0

# Sample acceptance criteria
MIN_CORNERS = 10
MAX_REPROJECTION_ERROR = 1.0  # pixels

INTRINSICS_PATH = "camera_intrinsics.npz"

CAMERA_SETUP = {
    "auto-focus": "false",
    "focus-abs": 512,
    "auto-white-balance-temp": "false",
    "white-balance-temp": 6500,
}

UVC_UTIL_PATH = "./uvc-util/src/uvc-util"


def load_poses():
    # Read 25 pose offsets and convert them to absolute robot poses.
    with POSES_PATH.open() as f:
        relative_poses = json.load(f)

    # Each pose must contain x, y, z, roll, pitch, and yaw.
    offsets = np.array(relative_poses, dtype=float)
    if offsets.shape != (25, 6):
        raise ValueError("poses.json must contain 25 poses with 6 values each.")

    # Add each offset to the same reference pose, not the previous pose.
    base = np.array(BASE_POSE)
    absolute_poses = (base + offsets).tolist()
    return relative_poses, absolute_poses


def initialize_camera():
    # Open the camera using the macOS AVFoundation backend.
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera.")
        # Read a frame before applying UVC controls.
        success, frame = camera.read()
        if not success:
            raise RuntimeError("Could not read initial frame.")
        # Apply the configured camera controls.
        # Default seems fine for this camera so no need for this
        # for control, value in CAMERA_SETUP.items():
        #     command = [
        #         UVC_UTIL_PATH,
        #         "-I",
        #         str(CAMERA_INDEX),
        #         "-s",
        #         f"{control}={value}",
        #     ]
        #     subprocess.run(
        #         command,
        #         check=True,
        #     )
        # Read back the controls to verify the settings.
        for control in CAMERA_SETUP:
            command = [UVC_UTIL_PATH, "-I", str(CAMERA_INDEX), "-S", control]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            print(result.stdout)
        # Keep the default camera resolution and report it.
        height, width = frame.shape[:2]
        print(f"Resolution: {width} x {height}")
        return camera
    except Exception:
        camera.release()
        raise


def initialize_robot():
    arm = XArmAPI(
        ROBOT_IP,
        is_radian=False,
    )
    try:
        # Enable motion and select normal position control.
        code = arm.motion_enable(enable=True)
        if code != 0:
            raise RuntimeError(f"Motion enable failed: {code}")

        code = arm.set_mode(mode=0)
        if code != 0:
            raise RuntimeError(f"Set mode failed: {code}")

        # Put the robot in the ready state.
        code = arm.set_state(state=0)
        if code != 0:
            raise RuntimeError(f"Set state failed: {code}")
    except Exception:
        arm.disconnect()
        raise
    return arm


def move_to_pose(arm, pose):
    # Move to an absolute pose and wait for the robot to settle.
    x, y, z, roll, pitch, yaw = pose
    code = arm.set_position(
        x=x,
        y=y,
        z=z,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        speed=ROBOT_SPEED,
        mvacc=ROBOT_ACC,
        is_radian=False,
        relative=False,
        wait=True,
    )
    if code != 0:
        raise RuntimeError(f"Robot motion failed: {code}")
    time.sleep(SETTLE_TIME)


def get_robot_pose(arm):
    """Read the actual robot pose and convert it to rotation and translation."""
    code, pose = arm.get_position(is_radian=False)
    if code != 0:
        raise RuntimeError(f"Robot pose read failed: {code}")

    x, y, z, roll, pitch, yaw = pose

    # Convert roll, pitch, and yaw (degrees) to a 3 x 3 rotation matrix.
    R_gripper2base = Rotation.from_euler(
        "xyz",
        [roll, pitch, yaw],
        degrees=True,
    ).as_matrix()

    # Translation from gripper to base, in mm.
    t_gripper2base = np.array(
        [x, y, z],
        dtype=np.float64,
    ).reshape(3, 1)

    return pose, R_gripper2base, t_gripper2base


def initialize_board():
    # Create the board model and its corner detector.
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH,
        MARKER_LENGTH,
        dictionary,
    )

    detector = cv2.aruco.CharucoDetector(board)

    return board, detector


def detect_board_pose(frame, board, detector, K, D):
    # Detect ChArUco corners in the grayscale image.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)

    # Reject detections with too few corners or collinear corners.
    if charuco_ids is None:
        return None

    if len(charuco_ids) < MIN_CORNERS:
        return None

    if board.checkCharucoCornersCollinear(charuco_ids):
        return None

    # Match known 3D board points to detected 2D image points.
    object_points, image_points = board.matchImagePoints(
        charuco_corners,
        charuco_ids,
    )

    # Estimate board pose relative to the camera.
    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        K,
        D,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return None

    # Convert the rotation vector to a rotation matrix.
    R_target2cam, _ = cv2.Rodrigues(rvec)

    # Check that the observed points are in front of the camera.
    points_board = object_points.reshape(-1, 3).T
    points_cam = R_target2cam @ points_board + tvec

    if np.any(points_cam[2] <= 0):
        return None

    # Compute reprojection error.
    projected_points, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        D,
    )

    detected = image_points.reshape(-1, 2)
    projected = projected_points.reshape(-1, 2)
    residuals = detected - projected

    # Root mean square distance between detected and projected corners.
    squared_distances = np.sum(residuals**2, axis=1)
    reprojection_error = np.sqrt(np.mean(squared_distances))

    return {
        "rvec": rvec,
        "tvec": tvec,
        "R_target2cam": R_target2cam,
        "t_target2cam": tvec,
        "corners": charuco_corners,
        "ids": charuco_ids,
        "num_corners": len(charuco_ids),
        "reprojection_error": float(reprojection_error),
    }


def collect_sample(camera, arm, board, detector, K, D):
    # Preview the board until the user accepts a valid sample.
    window = "ChArUco calibration"

    while True:
        success, frame = camera.read()

        if not success:
            raise RuntimeError("Camera read failed.")

        result = detect_board_pose(frame, board, detector, K, D)

        # Draw on a copy so the saved image has no overlays.
        preview = frame.copy()
        valid = False

        if result is not None:
            cv2.aruco.drawDetectedCornersCharuco(
                preview,
                result["corners"],
                result["ids"],
            )

            cv2.drawFrameAxes(
                preview,
                K,
                D,
                result["rvec"],
                result["tvec"],
                SQUARE_LENGTH * 2,
            )

            error = result["reprojection_error"]

            valid = error <= MAX_REPROJECTION_ERROR

            num_corners = result["num_corners"]
            message = f"Corners: {num_corners} | Error: {error:.3f} px"

        else:
            message = "Board not detected."

        # Green indicates a valid sample; red indicates an invalid one.
        if valid:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        cv2.putText(
            preview,
            message,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

        cv2.imshow(window, preview)

        key = cv2.waitKey(1) & 0xFF

        # Q or Esc: terminate collection.
        if key in (ord("q"), 27):
            raise KeyboardInterrupt

        # Space: accept the current sample.
        if key == ord(" ") and valid:

            # Record the measured pose, not just the commanded pose.
            pose, R_robot, t_robot = get_robot_pose(arm)

            return {
                "frame": frame,
                "timestamp": datetime.now().isoformat(),
                "robot_pose": pose,
                "R_gripper2base": R_robot,
                "t_gripper2base": t_robot,
                "board_pose": result,
            }


def make_transform(R, t):
    # Combine rotation and translation into a 4 x 4 transform.
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)

    return T


def save_sample(sample, index, commanded_pose, relative_pose, records):
    board_pose = sample["board_pose"]

    # Save the original camera frame.
    filename = f"pose_{index:03d}.png"
    image_path = OUTPUT_DIR / "images" / filename

    if not cv2.imwrite(
        str(image_path),
        sample["frame"],
    ):
        raise RuntimeError("Failed to save image.")

    # Build the two transforms needed for hand-eye calibration.
    T_gripper2base = make_transform(
        sample["R_gripper2base"],
        sample["t_gripper2base"],
    )

    T_target2cam = make_transform(
        board_pose["R_target2cam"],
        board_pose["t_target2cam"],
    )

    # Store the pose pair and detection details in JSON-compatible form.
    record = {
        "pose_id": index,
        "timestamp": sample["timestamp"],
        "image": f"images/{filename}",
        "reference_pose": REFERENCE_POSE,
        "relative_pose": relative_pose,
        "commanded_pose": commanded_pose,
        "actual_robot_pose": sample["robot_pose"],
        "T_gripper2base": T_gripper2base.tolist(),
        "T_target2cam": T_target2cam.tolist(),
        "board_rvec": board_pose["rvec"].tolist(),
        "board_tvec": board_pose["tvec"].tolist(),
        "charuco_ids": board_pose["ids"].tolist(),
        "charuco_corners": board_pose["corners"].tolist(),
        "num_corners": board_pose["num_corners"],
        "reprojection_error": board_pose["reprojection_error"],
    }

    records.append(record)

    # Replace JSON only after writing successfully.
    temp_path = OUTPUT_DIR / "poses.tmp"

    with open(temp_path, "w") as f:
        json.dump(records, f, indent=4)

    temp_path.replace(OUTPUT_DIR / "poses.json")


def main():
    # Load the target poses and check the configuration before moving.
    relative_poses, absolute_poses = load_poses()

    required = [
        SQUARES_X,
        SQUARES_Y,
        SQUARE_LENGTH,
        MARKER_LENGTH,
        ARUCO_DICT,
    ]

    if None in required:
        raise ValueError("Complete the calibration configuration.")

    # Load the camera matrix K and distortion coefficients D.
    with np.load(INTRINSICS_PATH) as intrinsics:
        K = intrinsics["K"]
        D = intrinsics["D"]

    board, detector = initialize_board()

    # Refuse to overwrite an existing collection.
    OUTPUT_DIR.mkdir(exist_ok=False)
    (OUTPUT_DIR / "images").mkdir()

    records = []
    arm = None
    camera = None

    try:
        camera = initialize_camera()

        arm = initialize_robot()

        cv2.namedWindow(
            "ChArUco calibration",
            cv2.WINDOW_NORMAL,
        )

        # Visit each target pose in the order specified in poses.json.
        for i in range(len(absolute_poses)):
            index = i + 1
            relative_pose = relative_poses[i]
            pose = absolute_poses[i]

            print(f"\nPose {index}/{len(absolute_poses)}")
            print(f"Relative: {relative_pose}")
            print(f"Target: {pose}")

            # Manual confirmation before robot motion.
            command = input("Check motion path. Press Enter to move or Q to quit: ")

            while command != "" and command.lower() != "q":
                command = input("Press Enter to move or Q to quit: ")
            if command.lower() == "q":
                break

            move_to_pose(arm, pose)

            print("Press Space to accept sample.")

            sample = collect_sample(
                camera,
                arm,
                board,
                detector,
                K,
                D,
            )

            save_sample(
                sample,
                index,
                pose,
                relative_pose,
                records,
            )

            print(f"Saved pose {index}. Total samples: {len(records)}")

    except KeyboardInterrupt:
        print("\nCollection interrupted.")

    finally:
        # Stop the robot and release hardware resources on exit.
        if arm is not None:
            arm.set_state(4)
            arm.disconnect()

        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()

        print(f"Collected {len(records)} pose pairs.")


if __name__ == "__main__":
    main()
