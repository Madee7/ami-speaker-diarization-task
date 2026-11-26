"""Build a complete interval timeline at millisecond resolution."""

from collections import Counter, defaultdict

from pyannote.core import Annotation, Segment

PAUSE_THRESHOLD = 0.3


def excerpt_reference(annotation, start, end, run_id):
    """Clip the source reference to the waveform slice and reset its clock."""
    reference = Annotation(uri=run_id)
    for segment, track, speaker in annotation.crop(Segment(start, end)).itertracks(
        yield_label=True
    ):
        reference[Segment(segment.start - start, segment.end - start), track] = speaker
    return reference


def build_timeline(annotation, duration, pause_threshold=PAUSE_THRESHOLD):
    changes = defaultdict(Counter)
    changes[0.0] = Counter()
    changes[duration] = Counter()

    for segment, _, speaker in annotation.itertracks(yield_label=True):
        start = min(duration, max(0.0, round(segment.start, 3)))
        end = min(duration, max(0.0, round(segment.end, 3)))
        if start < end:
            changes[start][speaker] += 1
            changes[end][speaker] -= 1

    active = Counter()
    rows = []
    boundaries = sorted(changes)
    for start, end in zip(boundaries, boundaries[1:]):
        active.update(changes[start])
        speakers = sorted(speaker for speaker, count in active.items() if count > 0)
        if rows and rows[-1]["active_speakers"] == speakers:
            rows[-1]["end_time"] = end
        else:
            rows.append({"start_time": start, "end_time": end, "active_speakers": speakers})

    event_types = ("pause", "single_speaker", "overlap")
    for index, row in enumerate(rows):
        count = len(row["active_speakers"])
        row["duration"] = round(row["end_time"] - row["start_time"], 9)
        row["event_type"] = event_types[min(count, 2)]
        row["meets_pause_threshold"] = count == 0 and row["duration"] >= pause_threshold
        if not row["meets_pause_threshold"]:
            continue
        if index == 0 or index == len(rows) - 1:
            row["pause_type"] = "boundary"
        else:
            before = rows[index - 1]["active_speakers"]
            after = rows[index + 1]["active_speakers"]
            if len(before) == len(after) == 1:
                row["pause_type"] = "intra_speaker" if before == after else "inter_speaker"

    return rows
