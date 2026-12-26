import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from agentweather.vintage_wind import blend_wind, cycle_for, reference_for_frame, references, verified_cycle


class VintageWindTests(unittest.TestCase):
    def setUp(self):
        self.cycle = pd.Timestamp("2026-08-01", tz="UTC")
        self.record = {"cycle": self.cycle.isoformat(), "available": "2026-08-01T12:15:00Z", "wind": list(range(48))}

    def test_late_release_and_midnight_alignment(self):
        hours = self.cycle + pd.to_timedelta([12, 13, 24, 35], unit="h")
        batch, _ = references(hours, {"2026-08-01": self.record})
        self.assertTrue(np.isnan(batch[0]).all())
        np.testing.assert_array_equal(batch[1:, [0, -1]], [[2, 25], [13, 36], [24, 47]])
        self.assertEqual(cycle_for(hours[-1]), self.cycle)
        self.assertEqual(cycle_for(hours[-1] + pd.Timedelta(hours=1)), self.cycle + pd.Timedelta(days=1))

    def test_fallback_and_short_arc_across_north(self):
        np.testing.assert_allclose(blend_wind(np.array([350., 10., 23.]), np.array([10., 350., np.nan]), .25),
                                   [355., 5., 23.])

    def test_graph_and_inference_share_one_unavailable_reference(self):
        frame = pd.DataFrame(index=[self.cycle + pd.Timedelta(hours=15)])
        response = (np.full((1, 24), np.nan), {"2026-08-01": {"fallback": "Timeout"}})
        with patch("agentweather.vintage_wind.references", return_value=response) as lookup:
            first = reference_for_frame(frame)
            self.assertFalse(first["applied"])
            self.assertEqual(first["directions"], [])
            self.assertEqual(reference_for_frame(frame), first)
            lookup.assert_called_once()

    def test_single_run_requires_original_publication_evidence(self):
        fields = {"utc_offset_seconds": 0, "hourly_units": {"wind_direction_10m": "°"},
                  "hourly": {"time": pd.date_range(self.cycle, periods=72, freq="h").astype(str).tolist(),
                             "wind_direction_10m": [45.] * 72}}
        stamps = {f"{i:03d}": self.record["available"] for i in range(11, 61)}
        self.assertEqual(verified_cycle(fields, stamps, self.cycle)["wind"], [45.] * 48)
        del stamps["059"]
        with self.assertRaises(KeyError):
            verified_cycle(fields, stamps, self.cycle)
