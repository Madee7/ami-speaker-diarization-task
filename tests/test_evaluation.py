import unittest

from pyannote.core import Annotation, Segment

from src.evaluation import evaluate
from src.timeline import build_timeline


class EvaluationTests(unittest.TestCase):
    def test_frame_grid_stays_within_audio_at_exact_boundary(self):
        duration = 64.04
        annotation = Annotation()
        annotation[Segment(0, duration)] = "A"
        timeline = build_timeline(annotation, duration)

        metrics = evaluate(annotation, annotation, timeline, timeline, duration)

        self.assertEqual(metrics["der"]["rate"], 0)
        self.assertEqual(metrics["speech_activity"]["f1"], 1)


if __name__ == "__main__":
    unittest.main()
