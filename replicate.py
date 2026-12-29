"""Recheck study results using a local snapshot. No source clips are bundled."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from quality import read

REV = "93625fe8042be012276b2d88fd27860c4ee68200"


def index(parquet):
    from huggingface_hub import HfApi

    d = pd.read_parquet(
        parquet, columns=["video_id", "file_name", "duration_ms", "fps", "resolution"]
    )
    d["video_id"] = d.video_id.astype(str)
    files = HfApi().list_repo_tree(
        "Shofo/shofo-tiktok-general-small",
        repo_type="dataset",
        revision=REV,
        path_in_repo="videos",
        recursive=True,
    )
    hashes = {f.path: f.lfs.sha256 for f in files if getattr(f, "lfs", None)}
    d["sha"] = d.file_name.map(hashes)
    assert len(d) == len(hashes) == d.sha.count() == d.video_id.nunique() == 57960
    repeats = d[d.duplicated("sha", False)]
    assert set(zip(repeats.video_id, repeats.sha)) == set(
        zip(read("repeats").video_id, read("repeats").sha)
    )
    assert set(d[d.duration_ms.eq(0) | d.fps.fillna(0).eq(0)].video_id) == set(
        read("screen").video_id
    )
    print(len(d), d.sha.nunique(), len(repeats))


def visual(files):
    import numpy as np

    from compare import compare

    pairs = read("pairs")
    for (a, b), rows in pairs.groupby(["a", "b"], sort=False):
        mae, _ = compare(files[a], files[b])
        print(a, b, mae.mean())
        assert np.allclose(rows.mae, mae, atol=0.002)
    with tempfile.TemporaryDirectory() as tmp:
        stats = Path(tmp) / "stats.txt"
        a, b = pairs.iloc[0][["a", "b"]]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(files[a].resolve()),
                "-i",
                str(files[b].resolve()),
                "-lavfi",
                "ssim=stats_file=stats.txt",
                "-an",
                "-f",
                "null",
                "-",
            ],
            check=True,
            cwd=tmp,
        )
        vals = [
            float(re.search(r"All:([0-9.]+)", line)[1])
            for line in stats.read_text().splitlines()
        ]
        print(len(vals), np.mean(vals))
        assert np.allclose(vals, read("similarity").ssim, atol=0.00001)
        for key in ["7596161717093010719", "6532709511457674255", a]:
            src = files[key].read_bytes()
            path = Path(tmp) / "control.mp4"
            path.write_bytes(src[: len(src) // 2])
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(path),
                    "-f",
                    "null",
                    "-",
                ],
                check=False,
                capture_output=True,
            )
            assert result.returncode and b"Invalid NAL unit size" in result.stderr
            print("Truncation detected", key)


def language(files, model_dir):
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(model_dir), device="cpu", compute_type="int8", cpu_threads=4
    )
    for r in read("speech").itertuples():
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(files[r.video_id]),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ]
        )
        _, info = model.transcribe(np.frombuffer(pcm, dtype="float32"), beam_size=3)
        print(
            r.video_id,
            info.language,
            round(info.language_probability, 4),
            r.detected,
            r.score,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()
    if args.parquet:
        index(args.parquet)
    if args.root:
        files = {
            r.video_id: args.root / r.file_name for r in read("sample").itertuples()
        }
        if args.model:
            language(files, args.model)
        else:
            visual(files)
    if not args.root and not args.parquet:
        ap.print_help()
