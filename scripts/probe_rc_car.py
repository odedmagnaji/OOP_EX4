"""Offline RTSP camera and UDP control calibration probe for Tech FPV Car."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.core.models import ControlCommand  # noqa: E402
from src.io.rc_car import TechFPVActuator, TechFPVCarConfig  # noqa: E402
from src.io.video_source import OpenCVVideoSource  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the RC car calibration probe."""
    parser = argparse.ArgumentParser(
        description="Safe RTSP video + UDP manual probe for Tech FPV Car."
    )
    parser.add_argument("--ip", default="172.16.11.1", help="RC car IP address.")
    parser.add_argument("--port", type=int, default=23458, help="UDP control port.")
    parser.add_argument(
        "--rtsp",
        default="rtsp://172.16.11.1/live/ch00_1",
        help="RTSP live stream URL.",
    )
    parser.add_argument(
        "--video-only",
        action="store_true",
        help="Stream/inspect camera only without sending UDP motor commands.",
    )
    parser.add_argument(
        "--save-frame",
        type=Path,
        default=None,
        help="Optional path to save a single calibration frame.",
    )
    parser.add_argument(
        "--record-sec",
        type=float,
        default=0.0,
        help="Optional duration in seconds to record an MP4 sample clip.",
    )
    parser.add_argument(
        "--record-out",
        type=Path,
        default=Path("outputs/probe_capture.mp4"),
        help="Output MP4 path when --record-sec > 0.",
    )
    parser.add_argument(
        "--invert-steering",
        action="store_true",
        help="Invert left/right steering direction.",
    )
    parser.add_argument(
        "--invert-throttle",
        action="store_true",
        help="Invert forward throttle direction.",
    )
    parser.add_argument(
        "--trim",
        type=int,
        default=0,
        help="Steering center trim offset around 0x80 (e.g. -10..10).",
    )
    parser.add_argument(
        "--max-throttle",
        type=int,
        default=0x8A,
        help="Maximum forward throttle byte (default 0x8A = 138).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the interactive RTSP + UDP calibration probe safely."""
    args = parse_args(argv)

    center = max(0x41, min(0xBF, 0x80 + args.trim))
    cfg = TechFPVCarConfig(
        car_ip=args.ip,
        control_port=args.port,
        rtsp_url=args.rtsp,
        steering_center=center,
        invert_steering=args.invert_steering,
        throttle_max_forward=args.max_throttle,
        invert_throttle=args.invert_throttle,
    )

    source: OpenCVVideoSource | None = None
    actuator: TechFPVActuator | None = None
    writer: cv2.VideoWriter | None = None

    try:
        source = OpenCVVideoSource(
            cfg.rtsp_url,
            fallback_fps=20.0,
            buffer_size=1,
        )
        print(
            f"[probe] Connected RTSP={cfg.rtsp_url} "
            f"size={source.frame_size} reported_fps={source.fps:.2f}"
        )

        if not args.video_only:
            actuator = TechFPVActuator(cfg, auto_start=True)
            print(
                f"[probe] UDP actuator ready -> {cfg.car_ip}:{cfg.control_port} "
                "(Keys: A/D steer, C center, W forward, SPACE stop, X e-stop, Q/ESC quit)"
            )

        if args.record_sec > 0.0:
            args.record_out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(args.record_out),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source.fps,
                source.frame_size,
            )

        wheel = 50.0
        speed = 0.0
        saved_snapshot = False
        frames = 0
        t_start = time.perf_counter()

        while True:
            packet = source.read_frame()
            if packet is None:
                print("[probe] Video stream ended or lost; stopping safely.")
                break

            frames += 1
            elapsed = max(1e-6, time.perf_counter() - t_start)
            measured_fps = frames / elapsed

            if args.save_frame is not None and not saved_snapshot:
                args.save_frame.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.save_frame), packet.image)
                print(f"[probe] Saved calibration frame to {args.save_frame}")
                saved_snapshot = True

            if writer is not None:
                writer.write(packet.image)
                if elapsed >= args.record_sec:
                    print(f"[probe] Recorded {args.record_sec:.1f}s to {args.record_out}")
                    writer.release()
                    writer = None

            cmd = ControlCommand.clamped(
                wheel=wheel,
                speed=speed,
                frame_index=packet.frame_index,
                timestamp_sec=packet.timestamp_sec,
            )
            if actuator is not None:
                actuator.apply_command(cmd)
                steer_b, throt_b = actuator.packet_builder.command_to_bytes(cmd)
            else:
                steer_b, throt_b = (cfg.steering_center, cfg.throttle_stop)

            display = packet.image.copy()
            cv2.putText(
                display,
                f"Wheel: {cmd.wheel:5.1f}%  Speed: {cmd.speed:5.1f}%  "
                f"Bytes: (0x{steer_b:02X}, 0x{throt_b:02X})  FPS: {measured_fps:4.1f}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Tech FPV Probe", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("a"), ord("A")):
                wheel = max(0.0, wheel - 10.0)
            elif key in (ord("d"), ord("D")):
                wheel = min(100.0, wheel + 10.0)
            elif key in (ord("c"), ord("C")):
                wheel = 50.0
            elif key in (ord("w"), ord("W")):
                speed = 50.0 if speed <= 0.0 else min(100.0, speed + 10.0)
            elif key == ord(" "):
                speed = 0.0
            elif key in (ord("x"), ord("X")):
                wheel = 50.0
                speed = 0.0
                if actuator is not None:
                    actuator.emergency_stop()

        print(f"[probe] Session finished: {frames} frames, avg_fps={measured_fps if frames else 0.0:.2f}")
        return 0
    except KeyboardInterrupt:
        print("\n[probe] Interrupted by user; shutting down safely.")
        return 0
    finally:
        if actuator is not None:
            actuator.emergency_stop()
            actuator.close()
        if writer is not None:
            writer.release()
        if source is not None:
            source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
