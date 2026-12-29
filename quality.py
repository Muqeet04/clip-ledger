import io
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent


def read(name):
    return pd.read_csv(
        ROOT / (name + ".csv"), dtype={"video_id": str, "a": str, "b": str, "sha": str}
    )


def review(min_score=0.75):
    speech = read("speech")
    strong = speech.score.ge(min_score) & speech.declared.eq(speech.detected)
    speech["decision"] = "Check language"
    speech.loc[strong, "decision"] = "Languages agree"
    speech.loc[strong & speech.written.ne(speech.detected), "decision"] = (
        "Possible translation"
    )
    return speech


def manifest(min_score=0.75):
    df = read("probes").merge(
        review(min_score), on="video_id", how="left", validate="one_to_one"
    )
    df = df.merge(
        read("sample")[["video_id", "file_name"]], on="video_id", validate="one_to_one"
    )
    df["decision"] = df.decision.fillna("Unassessed")
    df["video_ready"] = df.decoded & df.video.ne("none")
    df["split_group"] = df.video_id
    pair = read("pairs").iloc[0]
    df.loc[df.video_id.eq(pair.b), "split_group"] = pair.a
    df["asr_candidate"] = df.video_ready & df.decision.eq("Languages agree")
    return df


def groups():
    df = read("repeats")
    df["group_size"] = df.groupby("sha").video_id.transform("size")
    df["representative"] = df.groupby("sha").video_id.transform("first")
    df["extra_copy"] = df.video_id.ne(df.representative)
    return df.sort_values(["group_size", "sha"], ascending=[False, True])


def package(score=0.75):
    df, g, r = manifest(score), groups(), review(score)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, frame in [
            ("manifest", df),
            ("video", df[df.video_ready]),
            ("hold", df[~df.video_ready]),
            ("identical_files", g),
            ("review_metadata", read("screen")),
            ("speech", r),
        ]:
            z.writestr(name + ".csv", frame.to_csv(index=False))
        z.writestr("manifest.jsonl", df.to_json(orient="records", lines=True))
        z.writestr(
            "settings.txt",
            f"Language threshold {score}. Read video_id, representative and split_group as strings. Review metadata candidates before changes. No source media included.",
        )
    return buf.getvalue()
