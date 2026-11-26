"""Score speaker labels, speech activity, overlap, and conversation timing."""

from statistics import mean, median

import numpy as np
from pyannote.core import Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from sklearn.metrics import precision_recall_fscore_support

DER_COLLAR = 0.0
FRAME_SECONDS = 0.01


def frame_speaker_counts(rows, frame_times):
    end_times = [row["end_time"] for row in rows]
    counts = np.array([len(row["active_speakers"]) for row in rows])
    return counts[np.searchsorted(end_times, frame_times, side="right")]


def binary_scores(expected, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, average="binary", zero_division=0
    )
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def evaluate(reference, prediction, reference_rows, prediction_rows, duration):
    region = Timeline([Segment(0, duration)])
    metric = DiarizationErrorRate(collar=DER_COLLAR, skip_overlap=False)
    details = metric(reference, prediction, uem=region, detailed=True)
    total = details["total"]
    components = {
        "missed_speech": details["missed detection"],
        "false_alarm": details["false alarm"],
        "speaker_confusion": details["confusion"],
    }

    frame_starts = np.arange(0, duration, FRAME_SECONDS)
    # Floating-point steps can produce a final start at the audio endpoint.
    frame_starts = frame_starts[frame_starts < duration]
    frame_centers = (frame_starts + np.minimum(frame_starts + FRAME_SECONDS, duration)) / 2
    expected = frame_speaker_counts(reference_rows, frame_centers)
    predicted = frame_speaker_counts(prediction_rows, frame_centers)

    return {
        "der": {
            "rate": float(details["diarization error rate"]),
            "collar_seconds": DER_COLLAR,
            "overlap_scored": True,
            "component_rates": {
                key: float(value / total) if total else None for key, value in components.items()
            },
        },
        "overlap": binary_scores(expected >= 2, predicted >= 2),
        "speech_activity": binary_scores(expected > 0, predicted > 0),
    }


def duration_stats(durations):
    return {
        "count": len(durations),
        "mean_seconds": mean(durations) if durations else None,
        "median_seconds": median(durations) if durations else None,
        "max_seconds": max(durations) if durations else None,
    }


def conversational_stats(rows):
    speaker_spans = {}
    speech_seconds = overlap_seconds = silence_seconds = 0.0
    overlap_events = 0
    was_overlap = False
    pauses = []
    pause_types = {"intra_speaker": [], "inter_speaker": []}
    for row in rows:
        speakers = row["active_speakers"]
        length = row["duration"]
        if speakers:
            speech_seconds += length
        else:
            silence_seconds += length
            if row["meets_pause_threshold"]:
                pauses.append(length)
                pause_type = row.get("pause_type")
                if pause_type in pause_types:
                    pause_types[pause_type].append(length)

        overlap = len(speakers) >= 2
        if overlap:
            overlap_seconds += length
            overlap_events += not was_overlap
        was_overlap = overlap

        for speaker in speakers:
            spans = speaker_spans.setdefault(speaker, [])
            start, end = row["start_time"], row["end_time"]
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))

    turns = {
        speaker: [end - start for start, end in spans] for speaker, spans in speaker_spans.items()
    }
    total_speaker_seconds = sum(sum(durations) for durations in turns.values())
    return {
        "speakers": {
            speaker: {
                "speaking_seconds": sum(durations),
                "speaking_share_pct": 100 * sum(durations) / total_speaker_seconds,
                "turn_count": len(durations),
                "mean_turn_seconds": mean(durations),
                "median_turn_seconds": median(durations),
            }
            for speaker, durations in sorted(turns.items())
        },
        "overlap_seconds": overlap_seconds,
        "overlap_event_count": overlap_events,
        "overlap_pct_of_speech": 100 * overlap_seconds / speech_seconds if speech_seconds else 0.0,
        "silence_seconds": silence_seconds,
        "pauses": duration_stats(pauses),
        "pauses_by_type": {kind: duration_stats(values) for kind, values in pause_types.items()},
    }
