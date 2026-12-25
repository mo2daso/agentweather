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
