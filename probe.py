"""Verify repository bytes, then inspect streams and decode through EOF."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import pandas as pd


def inspect(path, r):
    if hashlib.sha256(path.read_bytes()).hexdigest() != r.sha:
        raise ValueError(f"Download mismatch: {path}")
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    v = next(
        (
            s
            for s in meta["streams"]
            if s["codec_type"] == "video" and not s["disposition"]["attached_pic"]
        ),
        None,
    )
    a = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
    run = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:v?",
            "-map",
            "0:a?",
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
    )
    ms = round(float(meta["format"]["duration"]) * 1000)
    res = f"{v['width']}x{v['height']}" if v else None
    fps = (
        round(float(Fraction(v["avg_frame_rate"])), 3)
        if v and v["avg_frame_rate"] != "0/0"
        else None
    )
    flags = []
    if run.returncode:
        flags.append("Decode failure")
    if not v:
        flags.append("No video stream")
    if v and res != r.resolution:
        flags.append("Dimensions")
    if v and (pd.isna(r.fps) or abs(fps - r.fps) > 1):
        flags.append("Frame rate")
    if v and abs(r.duration_ms - ms) > max(250, 0.02 * ms):
        flags.append("Duration")
    return {
        "video_id": str(r.video_id),
        "sha256": r.sha,
        "video": v["codec_name"] if v else "none",
        "audio": a["codec_name"] if a else "none",
        "decoded": not run.returncode,
        "listed_ms": r.duration_ms,
        "measured_ms": ms,
        "listed_size": r.resolution,
        "measured_size": res,
        "listed_fps": r.fps,
        "measured_fps": fps,
        "flags": " · ".join(flags) or "Clear",
    }


if __name__ == "__main__":
    import sys

    df = pd.read_csv(sys.argv[1], dtype={"video_id": str})
    base = Path(sys.argv[2])
    pd.DataFrame([inspect(base / r.file_name, r) for r in df.itertuples()]).to_csv(
        "probe_results.csv", index=False
    )
