# Clip Ledger

An independent audit of [Shofo TikTok General (Small)](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small/tree/93625fe8042be012276b2d88fd27860c4ee68200). The dashboard reads evidence tables offline. It never serves footage, sound, transcripts or comments. No affiliation with Shofo. The findings concern this public research snapshot.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest test_lab
python -m streamlit run app.py
```

## Evidence and limits

* **Index** — 57,960 unique IDs joined to 57,960 repository paths. 57,613 distinct LFS SHA-256 values. Of these, 221 values occur for 568 IDs, leaving 347 extra copies. Every repeated group has zero listed duration. Do not count them as verified visual duplicates. The representative is the smallest ID for traceability, with no claim about ownership or quality. The full queue contains 2,275 rows with zero duration or absent/zero fps, including 2,268 zero durations.
* **Sampling** — 41 discovery files selected for metadata anomalies, low byte rates, similar transcripts and language coverage. Follow-up files came from 518 English-tagged rows with at least 20 whitespace tokens, over six seconds and under 1.2 MB. Used pandas sample(16, random_state=42) in index order, positions 1–10 and 12–13. Both cohorts are purposive. The frozen manifest specifies the exact 53 files and hashes.
* **Delivery** — 53 matching SHA-256 values and successful FFmpeg decodes. Two MP3 and two AAC-only objects have .mp4 paths. The AAC-only entries even list 540×960 video dimensions. Of 49 videos, 30 differ in dimensions, seven have missing or discrepant frame rates and one has a material duration difference. Flags overlap. Listed values may describe an earlier rendition. Store measured fields separately. No verified damaged source was found. Three half-file test copies correctly failed strict decode. The test cannot exclude subtle artifacts.
* **Near duplicates** — Four hand-selected matching-transcript pairs. For each, seek to 12 normalized frame positions from 5% to 95%, downsample to 64×64 and compare mean absolute channel differences. One pair averaged 0.405 versus 51–86 for the others. FFmpeg SSIM on that pair's 1,939 frames averaged 0.99547. Different hashes and IDs, visually near-identical sequence. Keep the pair together before splitting. No claim of existing train/test leakage or exhaustive recall.
* **Speech** — 12 targeted clips, including English text with non-English original audio tags. Compare manually identified written language to local multilingual Whisper tiny detection using mono 16 kHz audio, CPU int8 and the original audio tag. At 0.75, six likely translations (Mandarin/Chinese, Portuguese twice, French, Urdu and Russian), three agreements and three uncertain. Scores are heuristic. No word accuracy or translation fidelity claim. Confirm with a fluent reviewer before training. Preserve translations separately and request source-language transcription when needed.

## Export

Use Repair & export to obtain non-destructive CSV tables and a JSONL manifest with string IDs. Keep IDs as text when importing. Use measured fields for the delivered file, split_group for splitting, and video_ready only to establish decodability and presence of a video stream. An ASR candidate still needs human verification. Source files remain unchanged.

## Optional replication

Use a local copy of the pinned dataset with paths as in sample.csv. Respect the dataset's research terms. The UI requires no source download. For lab work install FFmpeg and ffprobe on PATH, then in a separate environment install pandas, pyarrow, huggingface_hub, numpy, opencv-python-headless and faster-whisper 1.2.1. Use a local Systran/faster-whisper-tiny model directory. The index command queries the public repository tree. The other commands process local files.

```sh
python replicate.py --parquet /snapshot/metadata.parquet
python probe.py sample.csv /snapshot
python replicate.py --root /snapshot
python replicate.py --root /snapshot --model /models/faster-whisper-tiny
```

The probe verifies source hashes before decoding and writes probe_results.csv. A mismatch stops the run for re-fetch or investigation. FFmpeg or model versions may affect numerical results. See similarity.csv for frame-level evidence and speech.csv for the language annotations.
