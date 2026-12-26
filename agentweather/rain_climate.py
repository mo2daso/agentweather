"""Training-only local month/hour precipitation references for the 24 forecast leads."""
import numpy as np
import pandas as pd


def fit_rain_climate(frame):
    local = frame.index.tz_convert("Asia/Karachi")
    amount = frame["precipitation"].dropna()
    amount = amount.reindex(frame.index)
    samples = pd.DataFrame({"month": local.month, "hour": local.hour, "amount": amount.to_numpy()}).dropna()
    samples["probability"] = (samples.amount > .1).astype(float)
    outputs = ["amount", "probability"]
    annual = samples[outputs].mean()
    monthly = samples.groupby("month")[outputs].mean().reindex(range(1, 13)).fillna(annual)
    grid = pd.MultiIndex.from_product([range(1, 13), range(24)], names=["month", "hour"])
    groups = samples.groupby(["month", "hour"])
    totals = groups[outputs].sum().reindex(grid, fill_value=0).to_numpy()
    counts = groups.size().reindex(grid, fill_value=0).to_numpy()[:, None]
    # Pool sparse wet hours toward the corresponding month's observed rate.
    prior = np.repeat(monthly.to_numpy(), 24, axis=0)
    return ((totals + 48 * prior) / (counts + 48)).reshape(12, 24, 2)


def climate_predictions(table, issue_times):
    result = np.empty((len(issue_times), 24, 2))
    for lead in range(1, 25):
        local = (issue_times + pd.Timedelta(hours=lead)).tz_convert("Asia/Karachi")
        result[:, lead - 1] = table[local.month - 1, local.hour]
    return result


def add_rain_climate(base, climate):
    result = base.copy()
    result[:, :, [2, 7]] = .5 * base[:, :, [2, 7]] + .5 * climate
    return result

class RainRegime:
    """Shrink lead-specific rain estimates toward local month/hour climatology."""
    @staticmethod
    def regimes(x):
        recent = x["precipitation_mean_3h"].to_numpy() > .1 / 3
        humidity = np.digitize(x["relative_humidity_2m_now"], [50., 75., 90.])
        return recent * 4 + humidity

    def fit(self, x, targets, climate):
        self.climate = climate
        self.adjustments = np.empty((24, 12, 8, 2))
        regimes = self.regimes(x)
        prior = climate_predictions(climate, x.index)
        for h in range(24):
            local = (x.index + pd.Timedelta(hours=h + 1)).tz_convert("Asia/Karachi")
            group = (local.month.to_numpy() - 1) * 8 + regimes
            count = np.bincount(group, minlength=96)
            # Estimate departures from the seasonal hourly mean. Sparse groups shrink toward zero.
            for k, col in enumerate([2, 8]):
                residual = targets[:, h, col] - prior[:, h, k]
                total = np.bincount(group, weights=residual, minlength=96)
                self.adjustments[h, :, :, k] = (total / (count + 120)).reshape(12, 8)
        return self

    def predict(self, x):
        output = climate_predictions(self.climate, x.index)
        regimes = self.regimes(x)
        for h in range(24):
            month = (x.index + pd.Timedelta(hours=h + 1)).tz_convert("Asia/Karachi").month
            output[:, h, :] += self.adjustments[h, month - 1, regimes]
        output[:, :, 0] = np.maximum(output[:, :, 0], 0.)
        output[:, :, 1] = np.clip(output[:, :, 1], 0., 1.)
        return output
