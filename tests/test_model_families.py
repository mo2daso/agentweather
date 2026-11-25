import importlib.util
import unittest
import numpy as np
import pandas as pd

from agentweather.models import fit_ridge, ridge_predict, statistical_predict, lstm_network


class ModelFamilyTests(unittest.TestCase):
    def test_direct_ridge_produces_all_horizons(self):
        x = pd.DataFrame({"x": np.arange(32), "cycle": np.sin(np.arange(32))})
        y = np.ones((32, 24, 9))
        y[..., 8] = .1
        fitted = fit_ridge(x, y)
        prediction = ridge_predict(fitted, x.iloc[:2])
        self.assertEqual(prediction.shape, (2, 24, 8))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(((prediction[..., 7] >= 0) & (prediction[..., 7] <= 1)).all())

    def test_sarimax_ar1_forecast_matches_closed_form(self):
        # Zero regression coefficients and AR(1)=0.5 leave phi**h times current residual.
        parameters = np.r_[np.zeros(7), .5, 1]
        model = {"parameters": [parameters.copy() for _ in range(9)], "mean": np.zeros(9), "std": np.ones(9)}
        index = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
        prediction = statistical_predict(model, index, np.ones((2, 9)))
        self.assertAlmostEqual(prediction[0, 0, 1], .5)
        self.assertAlmostEqual(prediction[0, 1, 1], .25)
        self.assertAlmostEqual(prediction[0, 23, 1], .5**24)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install CPU PyTorch for the neural-network check")
    def test_lstm_has_explicit_sequence_and_horizon_dimensions(self):
        import torch
        model = lstm_network(14)
        with torch.no_grad():
            prediction = model(torch.zeros((2, 24, 14)))
        self.assertEqual(tuple(prediction.shape), (2, 24, 9))
        self.assertTrue(torch.isfinite(prediction).all())


if __name__ == "__main__":
    unittest.main()
