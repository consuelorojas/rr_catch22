
import unittest

from lib.segmentation import (
    label_window,
    filter_beat_annotations,
    get_patient_id,
)


class TestSegmentation(unittest.TestCase):

    def test_normal_window(self):
        self.assertEqual(
            label_window(["N", "N", "N"]), "N"
        )

    def test_ventricular_window(self):
        self.assertEqual(
            label_window(["N", "V", "N"]), "V"
        )

    def test_ventricular_with_other_beats(self):
        self.assertEqual(
            label_window(["A", "A", "V", "Q"]), "V"
        )

    def test_unclassifiable_beat(self):
        self.assertEqual(
            label_window(["N", "Q", "N"]), "Other"
        )

    def test_other_arrhythmia(self):
        self.assertEqual(
            label_window(["N", "A", "N"]), "Other"
        )

    def test_no_beats(self):
        self.assertEqual(
            label_window([]), "No_beats"
        )

    def test_annotation_filtering(self):

        samples = [0, 100, 200, 300, 400, 500]
        symbols = ["+", "N", "~", "Q", "|", "V"]

        beat_samples, beat_symbols = (
            filter_beat_annotations(samples, symbols)
        )

        self.assertEqual(
            beat_samples.tolist(),
            [100, 300, 500]
        )

        self.assertEqual(
            beat_symbols.tolist(),
            ["N", "Q", "V"]
        )

    def test_normal_with_non_beat_annotations(self):

        _, beat_symbols = filter_beat_annotations(
            [0, 100, 200, 300],
            ["+", "N", "~", "N"]
        )

        self.assertEqual(
            label_window(beat_symbols), "N"
        )

    def test_same_patient(self):

        self.assertEqual(
            get_patient_id("201"),
            get_patient_id("202")
        )

    def test_different_patients(self):

        self.assertNotEqual(
            get_patient_id("100"),
            get_patient_id("101")
        )


if __name__ == "__main__":
    unittest.main()
