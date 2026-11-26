"""Run pyannote and export RTTM, timeline, metrics, and a comparison plot."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import soundfile as sf
import torch
from pyannote.audio import Pipeline
from pyannote.database.util import load_rttm

from .evaluation import conversational_stats, evaluate
from .plotting import save_comparison
from .timeline import build_timeline, excerpt_reference

MODEL = "pyannote/speaker-diarization-community-1"
MODEL_REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Input audio readable by SoundFile")
    parser.add_argument("--reference", type=Path, help="Ground-truth RTTM for metrics and plot")
    parser.add_argument("--meeting-id", help="Reference recording ID if different from input filename")
    parser.add_argument("--start", type=float, default=0.0, help="Slice start in source seconds")
    parser.add_argument("--end", type=float, help="Slice end in source seconds")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plot-start", type=float, default=0.0, help="Plot start in slice seconds")
    parser.add_argument("--plot-duration", type=float, default=90.0, help="Plot length in seconds")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def write_timeline(path, rows):
    with path.open("w", encoding="utf-8") as file:
        file.write("[\n")
        for index, row in enumerate(rows):
            fields = {key: value for key, value in row.items() if key != "meets_pause_threshold"}
            if index:
                file.write(",\n")
            file.write("  " + json.dumps(fields, allow_nan=False))
        file.write("\n]\n")


def format_metrics(data, depth=0):
    """Keep each set of scores or speaker statistics on one line."""
    if isinstance(data, float):
        data = round(data, 6)
    if not isinstance(data, dict):
        return json.dumps(data, allow_nan=False)
    if not any(isinstance(value, dict) for value in data.values()):
        fields = [f"{json.dumps(key)}: {format_metrics(value)}" for key, value in data.items()]
        return "{" + ", ".join(fields) + "}"
    indent = "  " * depth
    fields = [
        f"{indent}  {json.dumps(key)}: {format_metrics(value, depth + 1)}"
        for key, value in data.items()
    ]
    return "{\n" + ",\n".join(fields) + "\n" + indent + "}"


def main():
    args = parse_args()
    audio = sf.info(args.audio)
    sample_rate = audio.samplerate
    start_frame = round(args.start * sample_rate)
    end_frame = audio.frames if args.end is None else round(args.end * sample_rate)
    if not 0 <= start_frame < end_frame <= audio.frames:
        raise SystemExit(f"Choose a positive slice within the {audio.duration:.6f} s recording.")
    start, end = start_frame / sample_rate, end_frame / sample_rate
    duration = (end_frame - start_frame) / sample_rate
    meeting_id = args.meeting_id or args.audio.stem.removesuffix(".Mix-Headset")
    if Path(meeting_id).name != meeting_id or not meeting_id or any(c.isspace() for c in meeting_id):
        raise SystemExit("Use a meeting ID without spaces or path separators.")
    run_id = meeting_id
    if start_frame != 0 or end_frame != audio.frames:
        run_id = f"{meeting_id}.{start:g}-{end:g}s"

    reference = None
    if args.reference:
        plot_end = args.plot_start + args.plot_duration
        if not (60 <= args.plot_duration <= 120 and 0 <= args.plot_start < plot_end <= duration):
            raise SystemExit("Set a 60–120 s plot interval within the analyzed audio.")
        references = load_rttm(args.reference)
        if meeting_id not in references:
            raise SystemExit(f"Reference RTTM has no recording ID {meeting_id!r}.")
        reference = excerpt_reference(references[meeting_id], start, end, run_id)
        reference_rows = build_timeline(reference, duration)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run with --device cpu.")

    waveform, _ = sf.read(
        args.audio, start=start_frame, stop=end_frame, dtype="float32", always_2d=True
    )
    waveform = torch.from_numpy(waveform.mean(axis=1, dtype="float32")).unsqueeze(0)
    print(f"Running {run_id} on {device} ({duration:.2f} s)", flush=True)
    pipeline = Pipeline.from_pretrained(MODEL, revision=MODEL_REVISION)
    pipeline.to(torch.device(device))

    started = perf_counter()
    output = pipeline({"waveform": waveform, "sample_rate": sample_rate})
    if device == "cuda":
        torch.cuda.synchronize()
    runtime = perf_counter() - started
    prediction = excerpt_reference(output.speaker_diarization, 0, duration, run_id)
    prediction_rows = build_timeline(prediction, duration)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / run_id
    with base.with_name(base.name + ".predicted.rttm").open("w", encoding="utf-8") as file:
        prediction.write_rttm(file)
    write_timeline(base.with_name(base.name + ".timeline.json"), prediction_rows)

    print(f"Predicted {len(prediction.labels())} speaker(s), {runtime * 60 / duration:.2f} s per audio minute",
          flush=True)
    if reference is None:
        return

    metrics = evaluate(reference, prediction, reference_rows, prediction_rows, duration)
    metrics["conversation"] = {
        "reference": conversational_stats(reference_rows),
        "prediction": conversational_stats(prediction_rows),
    }
    base.with_name(base.name + ".metrics.json").write_text(
        format_metrics(metrics) + "\n", encoding="utf-8"
    )
    save_comparison(
        base.with_name(base.name + ".comparison.png"), reference, prediction,
        reference_rows, prediction_rows, args.plot_start, plot_end, source_offset=start,
    )


if __name__ == "__main__":
    main()
