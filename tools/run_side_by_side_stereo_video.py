#!/usr/bin/env python3

"""Run PyCuVSLAM on a side-by-side stereo video."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

import cuvslam as vslam


DISTORTION_MODEL_MAP = {
    "pinhole": (vslam.Distortion.Model.Pinhole, 0),
    "equidistant": (vslam.Distortion.Model.Fisheye, 4),
    "fisheye": (vslam.Distortion.Model.Fisheye, 4),
    "brown": (vslam.Distortion.Model.Brown, 5),
    "brown5k": (vslam.Distortion.Model.Brown, 5),
    "polynomial": (vslam.Distortion.Model.Polynomial, 8),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Track a horizontally concatenated stereo video with PyCuVSLAM and "
            "save the trajectory in TUM format."
        )
    )
    parser.add_argument("--video", required=True, help="Path to the side-by-side stereo video.")
    parser.add_argument("--calib", required=True, help="Path to the stereo calibration YAML file.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the trajectory file will be written.",
    )
    parser.add_argument(
        "--output-name",
        default="",
        help="Optional output filename. Defaults to <video_stem>_trajectory_tum.txt.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="Override video FPS. Defaults to the FPS reported by the video metadata.",
    )
    parser.add_argument(
        "--rectified-stereo-camera",
        action="store_true",
        help="Enable this only if the stereo video is already rectified and undistorted.",
    )
    parser.add_argument(
        "--swap-left-right",
        action="store_true",
        help="Swap the left and right halves before tracking.",
    )
    parser.add_argument(
        "--cam1-transform-mode",
        choices=("invert", "direct"),
        default="invert",
        help=(
            "How to interpret cam1.T_cn_cnm1 from the calibration file. "
            "'invert' matches common Kalibr-style exports."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional cap on the number of frames to process. 0 means process all frames.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_distortion(model_name: str, coeffs: list[float]) -> vslam.Distortion:
    model_key = model_name.lower()
    if model_key not in DISTORTION_MODEL_MAP:
        raise ValueError(f"Unsupported distortion model: {model_name}")

    model_enum, expected_len = DISTORTION_MODEL_MAP[model_key]
    if expected_len == 0:
        return vslam.Distortion(model_enum)

    if len(coeffs) != expected_len:
        raise ValueError(
            f"Distortion model '{model_name}' expects {expected_len} coefficients, "
            f"got {len(coeffs)}"
        )
    return vslam.Distortion(model_enum, coeffs)


def make_camera(cam_cfg: dict) -> vslam.Camera:
    intrinsics = cam_cfg["intrinsics"]
    resolution = cam_cfg["resolution"]

    if len(intrinsics) != 4:
        raise ValueError(f"Expected 4 intrinsics values [fx, fy, cx, cy], got {intrinsics}")
    if len(resolution) != 2:
        raise ValueError(f"Expected 2 resolution values [width, height], got {resolution}")

    cam = vslam.Camera()
    cam.focal = tuple(intrinsics[:2])
    cam.principal = tuple(intrinsics[2:4])
    cam.size = tuple(resolution)
    cam.distortion = get_distortion(
        cam_cfg["distortion_model"],
        cam_cfg.get("distortion_coeffs", []),
    )
    return cam


def pose_from_matrix(matrix: np.ndarray) -> vslam.Pose:
    return vslam.Pose(
        rotation=Rotation.from_matrix(matrix[:3, :3]).as_quat(),
        translation=matrix[:3, 3],
    )


def build_rig(calib: dict, cam1_transform_mode: str) -> tuple[vslam.Rig, float]:
    cam0 = make_camera(calib["cam0"])
    cam1 = make_camera(calib["cam1"])

    cam0.rig_from_camera = vslam.Pose(rotation=[0, 0, 0, 1], translation=[0, 0, 0])

    transform = np.asarray(calib["cam1"]["T_cn_cnm1"], dtype=float)
    if transform.shape != (4, 4):
        raise ValueError(
            f"cam1.T_cn_cnm1 must be a 4x4 matrix, got shape {transform.shape}"
        )
    if cam1_transform_mode == "invert":
        transform = np.linalg.inv(transform)
    cam1.rig_from_camera = pose_from_matrix(transform)

    baseline = float(np.linalg.norm(transform[:3, 3]))
    return vslam.Rig(cameras=[cam0, cam1], imus=[]), baseline


def get_tracker(rectified_stereo_camera: bool) -> vslam.Tracker:
    cfg = vslam.Tracker.OdometryConfig(
        odometry_mode=vslam.Tracker.OdometryMode.Multicamera,
        rectified_stereo_camera=rectified_stereo_camera,
        async_sba=False,
        use_gpu=True,
        use_motion_model=True,
        use_denoising=False,
        enable_observations_export=False,
        enable_landmarks_export=False,
        enable_final_landmarks_export=False,
    )
    return cfg


def output_path_for(video_path: Path, output_dir: Path, output_name: str) -> Path:
    if output_name:
        return output_dir / output_name
    return output_dir / f"{video_path.stem}_trajectory_tum.txt"


def stats_path_for(trajectory_path: Path) -> Path:
    return trajectory_path.with_name(f"{trajectory_path.stem}_stats.json")


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def main() -> int:
    args = parse_args()

    video_path = Path(args.video).expanduser().resolve()
    calib_path = Path(args.calib).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_path_for(video_path, output_dir, args.output_name)
    stats_path = stats_path_for(trajectory_path)

    calib = load_yaml(calib_path)
    rig, baseline = build_rig(calib, args.cam1_transform_mode)

    tracker_cfg = get_tracker(args.rectified_stereo_camera)
    tracker = vslam.Tracker(rig, tracker_cfg)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(args.fps) if args.fps > 0 else float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width % 2 != 0:
        raise ValueError(f"Video width must be even for side-by-side stereo input, got {width}")

    half_width = width // 2
    expected_size = tuple(calib["cam0"]["resolution"])
    if (half_width, height) != expected_size:
        raise ValueError(
            "Split frame size does not match calibration: "
            f"video halves are {(half_width, height)}, calibration expects {expected_size}"
        )

    dt_ns = int(1e9 / fps)
    tracked_frames = 0
    lost_frames = 0
    processed_frames = 0
    track_time_s = 0.0
    end_to_end_time_s = 0.0

    print(f"cuVSLAM version: {vslam.get_version()}")
    print(f"Video: {video_path}")
    print(f"Calibration: {calib_path}")
    print(f"Output trajectory: {trajectory_path}")
    print(f"Output stats: {stats_path}")
    print(f"Video metadata: {width}x{height}, fps={fps:.6f}, frames={frame_count}")
    print(f"Stereo half size: {half_width}x{height}")
    print(f"Estimated baseline: {baseline:.6f} m")
    print(f"rectified_stereo_camera={args.rectified_stereo_camera}")
    print(f"swap_left_right={args.swap_left_right}")
    print(f"cam1_transform_mode={args.cam1_transform_mode}")

    wall_start_s = time.perf_counter()
    with trajectory_path.open("w", encoding="utf-8") as output_file:
        frame_id = 0
        while True:
            if args.max_frames > 0 and frame_id >= args.max_frames:
                break

            frame_start_s = time.perf_counter()
            ok, frame_bgr = cap.read()
            if not ok:
                break

            left_bgr = frame_bgr[:, :half_width]
            right_bgr = frame_bgr[:, half_width:]
            if args.swap_left_right:
                left_bgr, right_bgr = right_bgr, left_bgr

            left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
            right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)

            timestamp_ns = frame_id * dt_ns
            track_start_s = time.perf_counter()
            odom_pose_estimate, _ = tracker.track(timestamp_ns, [left_rgb, right_rgb])
            track_time_s += time.perf_counter() - track_start_s

            if odom_pose_estimate.world_from_rig is None:
                lost_frames += 1
            else:
                pose = odom_pose_estimate.world_from_rig.pose
                tx, ty, tz = pose.translation
                qx, qy, qz, qw = pose.rotation
                output_file.write(
                    f"{timestamp_ns / 1e9:.9f} "
                    f"{tx:.9f} {ty:.9f} {tz:.9f} "
                    f"{qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n"
                )
                tracked_frames += 1

            processed_frames += 1
            end_to_end_time_s += time.perf_counter() - frame_start_s

            if frame_id % 50 == 0:
                print(
                    f"frame={frame_id}/{frame_count}, "
                    f"tracked={tracked_frames}, lost={lost_frames}"
                )

            frame_id += 1

    cap.release()
    wall_time_s = time.perf_counter() - wall_start_s

    processed_video_duration_s = safe_divide(processed_frames, fps)
    tracking_success_rate = safe_divide(tracked_frames, processed_frames)
    end_to_end_fps = safe_divide(processed_frames, wall_time_s)
    tracker_only_fps = safe_divide(processed_frames, track_time_s)
    realtime_factor = safe_divide(processed_video_duration_s, wall_time_s)
    avg_end_to_end_ms = safe_divide(end_to_end_time_s * 1000.0, processed_frames)
    avg_track_ms = safe_divide(track_time_s * 1000.0, processed_frames)

    stats = {
        "video_path": str(video_path),
        "calib_path": str(calib_path),
        "trajectory_path": str(trajectory_path),
        "fps": fps,
        "video_width": width,
        "video_height": height,
        "video_frame_count": frame_count,
        "processed_frames": processed_frames,
        "tracked_frames": tracked_frames,
        "lost_frames": lost_frames,
        "tracking_success_rate": tracking_success_rate,
        "processed_video_duration_s": processed_video_duration_s,
        "wall_time_s": wall_time_s,
        "end_to_end_time_s": end_to_end_time_s,
        "track_time_s": track_time_s,
        "avg_end_to_end_ms_per_frame": avg_end_to_end_ms,
        "avg_track_ms_per_frame": avg_track_ms,
        "end_to_end_fps": end_to_end_fps,
        "tracker_only_fps": tracker_only_fps,
        "realtime_factor": realtime_factor,
        "estimated_baseline_m": baseline,
        "rectified_stereo_camera": args.rectified_stereo_camera,
        "swap_left_right": args.swap_left_right,
        "cam1_transform_mode": args.cam1_transform_mode,
        "max_frames": args.max_frames,
    }
    with stats_path.open("w", encoding="utf-8") as stats_file:
        json.dump(stats, stats_file, indent=2)

    print("Tracking finished.")
    print(f"Processed frames: {processed_frames}")
    print(f"Tracked frames: {tracked_frames}")
    print(f"Lost frames: {lost_frames}")
    print(f"Tracking success rate: {tracking_success_rate * 100:.2f}%")
    print(f"Wall time: {wall_time_s:.3f} s")
    print(f"End-to-end time (sum over frames): {end_to_end_time_s:.3f} s")
    print(f"Tracker-only time (sum over frames): {track_time_s:.3f} s")
    print(f"Average end-to-end latency: {avg_end_to_end_ms:.3f} ms/frame")
    print(f"Average tracker latency: {avg_track_ms:.3f} ms/frame")
    print(f"End-to-end throughput: {end_to_end_fps:.3f} fps")
    print(f"Tracker-only throughput: {tracker_only_fps:.3f} fps")
    print(f"Realtime factor: {realtime_factor:.3f}x")
    print(f"Trajectory saved to: {trajectory_path}")
    print(f"Stats saved to: {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
