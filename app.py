import altair as alt
import pandas as pd
import streamlit as st

from quality import groups, manifest, package, read, review

st.set_page_config(page_title="Clip Ledger · Shofo audit", page_icon="◫", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1200px;padding-top:3.5rem}
h1,h2,h3{letter-spacing:-.035em}
div[data-testid="stMetric"]{border:1px solid #d5e3e1;background:var(--secondary-background-color);padding:14px 18px;border-radius:14px}
div[data-testid="stMetricValue"]{font-weight:650;color:#119c8d;letter-spacing:-.04em}
.stTabs [role=tab]{padding:0 12px;font-weight:600}
.kicker{font:700 12px monospace;letter-spacing:.12em;color:#119c8d}
</style><div class="kicker">CLIP LEDGER &nbsp; / &nbsp; INDEPENDENT DATASET AUDIT</div>""",
    unsafe_allow_html=True,
)
st.title("Can these clips train a video model?")
st.markdown(
    "[Shofo TikTok General (Small)](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small/tree/93625fe8042be012276b2d88fd27860c4ee68200) · 57,960 index rows and file hashes · 53 targeted downloads · 12 speech checks"
)


def metrics(items):
    for c, (label, value) in zip(st.columns(len(items)), items):
        c.metric(label, value)


def table(df):
    st.dataframe(
        df, hide_index=True, width="stretch", height=min(340, 40 + 36 * len(df))
    )


def chart(df, x, y):
    c = (
        alt.Chart(df)
        .mark_line(color="#008477", strokeWidth=2)
        .encode(
            x=alt.X(x + ":Q", title=x.title()),
            y=alt.Y(y + ":Q", scale=alt.Scale(zero=False), title=y.upper()),
            tooltip=[x, y],
        )
    )
    st.altair_chart(c.properties(height=200), width="stretch")


g = groups()
p = read("probes")
metrics(
    [
        ("Extra identical files", int(g.extra_copy.sum())),
        ("Size mismatches", "30 / 49 videos"),
        ("Audio only", "4 / 53 files"),
        ("Decode failures", "0 / 53 files"),
    ]
)
st.caption(
    "Targeted checks enrich for suspicious cases. Sample rates cannot be projected to the full dataset."
)
overview, dups, sound, export = st.tabs(
    ["File integrity", "Duplicates", "Speech alignment", "Repair & export"]
)
with overview:
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Where the index diverges")
        pick = st.segmented_control(
            "Cohort",
            ["All", "Discovery", "Follow-up"],
            default="All",
            label_visibility="collapsed",
        )
        q = p if pick in (None, "All") else p[p.cohort.eq(pick)]
        labels = [
            "Dimensions",
            "Frame rate",
            "No video stream",
            "Duration",
            "Decode failure",
        ]
        counts = pd.DataFrame(
            {
                "Check": labels,
                "Files": [int(q["flags"].str.contains(k).sum()) for k in labels],
            }
        )
        bars = alt.Chart(counts).encode(
            y=alt.Y("Check:N", sort=labels, title=None, axis=alt.Axis(labelLimit=160)),
            x=alt.X(
                "Files:Q",
                scale=alt.Scale(domain=[0, max(counts.Files) + 3]),
                title=None,
                axis=alt.Axis(tickMinStep=1),
            ),
            tooltip=["Check", "Files"],
        )
        st.altair_chart(
            (
                bars.mark_bar(color="#007d72", size=17, cornerRadiusEnd=5)
                + bars.mark_text(align="left", dx=6, color="#718b92").encode(
                    text="Files:Q"
                )
            ).properties(height=185),
            width="stretch",
        )
        st.caption(
            f"{len(q)} files · checks overlap. Dimensions use the delivered video stream."
        )
    with right, st.container(border=True):
        st.markdown("**One playable clip, listed at zero**")
        st.subheader("0 ms → 14,512 ms")
        st.code("6532709511457674255", language=None)
        st.write(
            "FFmpeg decoded a 540 × 960 H.264 stream at 30 fps. Filtering on positive duration would discard it."
        )
        st.caption(
            "The full index contains 2,268 zero durations. Only inspected files warrant corrections."
        )
    issue = st.selectbox("Inspect findings", ["All files"] + labels + ["Clear"])
    rows = q if issue == "All files" else q[q["flags"].str.contains(issue)]
    table(
        rows[
            [
                "video_id",
                "flags",
                "listed_size",
                "measured_size",
                "listed_ms",
                "measured_ms",
                "listed_fps",
                "measured_fps",
                "video",
                "audio",
            ]
        ]
    )
    with st.expander("Sampling, integrity and thresholds"):
        st.write(
            "41 discovery files include duplicate candidates, missing fields, low byte rates and multilingual examples. The follow-up covers 12 additional small, English-tagged speech files. Nine had dimension mismatches. Original upload dimensions may differ from the delivered encoding."
        )
        st.write(
            "All 53 matched their repository SHA-256. FFmpeg decoded all audio and video streams to EOF with -xerror. Two MP3 and two AAC files lack video. Three deliberately truncated local copies all failed the same decode test. These controls are excluded from source counts."
        )
        st.write(
            "Flag dimensions on any difference, frame rate if missing or off by more than 1 fps, and duration for differences exceeding both 250 ms and 2%."
        )
with dups:
    st.subheader("Different IDs, almost identical frames")
    pair = read("pairs")
    s = read("similarity")
    st.write(
        "Two 64.63-second files have different hashes. Group both in the same train or evaluation split to avoid leakage."
    )
    st.code(pair.a.iloc[0] + "   ↔   " + pair.b.iloc[0], language=None)
    metrics(
        [
            ("Aligned frames", f"{len(s):,}"),
            ("Mean SSIM", f"{s.ssim.mean():.5f}"),
            ("Lowest SSIM", f"{s.ssim.min():.5f}"),
        ]
    )
    chart(s, "frame", "ssim")
    st.caption(
        "SSIM measures structural similarity. Values near 1 indicate visually similar frames. The vertical scale is zoomed."
    )
    st.markdown("**Four pairs with matching transcript text**")
    table(
        pair.groupby(["a", "b"], sort=False)
        .mae.mean()
        .round(3)
        .reset_index(name="Mean pixel difference")
    )
    st.caption(
        "Mean absolute difference on 12 aligned 64 × 64 samples, scale 0–255. Only the first pair had full-frame SSIM verification. Text alone never triggers a merge."
    )
    st.subheader("Identical file hashes across the full index")
    st.write(
        "568 IDs share 221 hashes. All have zero listed duration. Media type remains unverified for these groups. Keep a mapping to the original IDs."
    )
    size = st.slider("Minimum copies per group", 2, 22, 2)
    table(
        g[g.group_size >= size][
            ["video_id", "group_size", "representative", "extra_copy", "sha"]
        ]
    )
with sound:
    st.subheader("Separate speech from translation")
    st.write(
        "The written language was reviewed manually. Whisper tiny estimated the spoken language independently. Check possible translations before using them as verbatim speech labels."
    )
    score = st.slider("Minimum language score", 0.5, 1.0, 0.75, 0.05)
    r = review(score)
    metrics(
        [
            (key, int(r.decision.eq(key).sum()))
            for key in ["Possible translation", "Languages agree", "Check language"]
        ]
    )
    table(r[["video_id", "declared", "written", "detected", "score", "decision"]])
    st.caption(
        "Declared = original audio tag. Detected = Whisper language. The score is a model output, not a calibrated probability. Agreement does not verify individual words. The slider updates the exported review queue."
    )
with export:
    st.subheader("Keep the source. Repair the training index.")
    df = manifest(score)
    st.write(
        "Use measured fields for local playback and retain listed values for provenance. Route audio-only files away from video training. Assign related videos to one split. Review speech labels before accepting them."
    )
    metrics(
        [
            ("Playable videos", int(df.video_ready.sum())),
            ("Split groups", df[df.video_ready].split_group.nunique()),
            ("Audio-only holds", int((~df.video_ready).sum())),
        ]
    )
    st.download_button(
        "Download review package",
        package(score),
        "clip-ledger.zip",
        "application/zip",
        type="primary",
    )
    st.caption(
        "Includes all sampled decisions, eligible videos, held files, hash groups, the full zero-duration or missing/zero-fps queue and language review. Import IDs as text."
    )
    table(
        df[
            [
                "video_id",
                "video_ready",
                "measured_size",
                "measured_ms",
                "measured_fps",
                "split_group",
                "decision",
            ]
        ]
    )
