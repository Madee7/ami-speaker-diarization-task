"""Plot a common excerpt for reference and predicted speaker activity."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from pyannote.core import Segment

from .timeline import PAUSE_THRESHOLD

PAUSE_COLOR = "#dbe3ed"
OVERLAP_COLOR = "#fbbf24"


def save_comparison(
    path, reference, prediction, reference_rows, prediction_rows, start, end, source_offset=0
):
    figure = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    region = Segment(start, end)
    for ax, annotation, rows, title in zip(
        axes, (reference, prediction), (reference_rows, prediction_rows),
        ("Ground truth", "Prediction")
    ):
        for row in rows:
            left = max(start, row["start_time"])
            right = min(end, row["end_time"])
            if left >= right:
                continue
            if row["event_type"] == "overlap":
                ax.axvspan(left + source_offset, right + source_offset, color=OVERLAP_COLOR, lw=0)
            elif row["meets_pause_threshold"]:
                ax.axvspan(left + source_offset, right + source_offset, color=PAUSE_COLOR, lw=0)

        cropped = annotation.crop(region)
        speakers = cropped.labels()
        for lane, speaker in enumerate(speakers):
            turns = [
                (segment.start + source_offset, segment.duration)
                for segment in cropped.label_timeline(speaker).support()
            ]
            ax.broken_barh(turns, (lane - 0.32, 0.64), facecolors="#173f70", zorder=2)
        ax.set(
            yticks=range(len(speakers)),
            yticklabels=speakers,
            ylim=(-0.65, max(1, len(speakers)) - 0.35),
        )
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)

    axes[0].legend(
        handles=[
            Patch(facecolor=OVERLAP_COLOR, label="Overlap"),
            Patch(facecolor=PAUSE_COLOR, label=f"Pause ≥ {PAUSE_THRESHOLD:g} s"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncols=2,
        frameon=False,
    )
    axes[1].set(xlim=(start + source_offset, end + source_offset), xlabel="Time in recording (s)")
    figure.suptitle(f"{reference.uri} speaker activity")
    figure.savefig(path, dpi=160)
