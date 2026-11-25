"""Three model families, each able to forecast horizons 1 through 24."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import decode, calendar


def fit_ridge(features, y):
    scaler = StandardScaler().fit(features)
    with threadpool_limits(limits=1):
        model = Ridge(alpha=10).fit(scaler.transform(features), y.reshape(len(y), -1))
    return {"scaler": scaler, "model": model}


def ridge_predict(model, features):
    with threadpool_limits(limits=1):
        raw = model["model"].predict(model["scaler"].transform(features))
    return decode(raw.reshape(len(features), 24, 9))


def fit_statistical(index, values):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    x = calendar(index)
    mean, std = values.mean(axis=0), values.std(axis=0)
    std = np.maximum(std, 1e-6)
    fits, diagnostics = [], []
    for col in range(values.shape[1]):
        with threadpool_limits(limits=1):
            result = SARIMAX((values[:, col]-mean[col])/std[col], exog=x, order=(1, 0, 0),
                             trend="n", enforce_stationarity=True).fit(disp=False, maxiter=100, low_memory=True)
        if not np.isfinite(result.params).all() or not result.mle_retvals.get("converged", False):
            raise ValueError(f"SARIMAX did not converge for encoded output {col}")
        fits.append(np.asarray(result.params))
        diagnostics.append({"output": col, "converged": True, "aic": float(result.aic)})
    return {"parameters": fits, "mean": mean, "std": std, "diagnostics": diagnostics}


def statistical_predict(model, index, current):
    current_x = calendar(index)
    standardized = (current-model["mean"])/model["std"]
    values = np.empty((len(index), 24, 9))
    import pandas as pd
    for h in range(1, 25):
        future_x = calendar(index + pd.Timedelta(hours=h))
        for col, params in enumerate(model["parameters"]):
            beta, phi = params[:current_x.shape[1]], params[current_x.shape[1]]
            values[:, h-1, col] = (future_x@beta + phi**h*(standardized[:, col]-current_x@beta))*model["std"][col]+model["mean"][col]
    return decode(values)


def lstm_network(inputs, hidden=32):
    import torch
    class ForecastLSTM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(inputs, hidden, batch_first=True)
            self.head = torch.nn.Linear(hidden, 24*9)

        def forward(self, x):
            sequence, _ = self.lstm(x)
            return self.head(sequence[:, -1]).reshape(-1, 24, 9)
    return ForecastLSTM()


def fit_lstm(sequences, targets, epochs=8):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    x_mean, x_std = sequences.mean(axis=(0, 1)), np.maximum(sequences.std(axis=(0, 1)), 1e-6)
    y_mean, y_std = targets[..., :8].mean(axis=(0, 1)), np.maximum(targets[..., :8].std(axis=(0, 1)), 1e-6)
    x = torch.tensor((sequences-x_mean)/x_std, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    y[..., :8] = (y[..., :8]-torch.tensor(y_mean))/torch.tensor(y_std)
    model = lstm_network(x.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    losses = []
    for epoch in range(epochs):
        total = 0
        model.train()
        # Ordered batches; neither validation nor future labels enter training.
        for start in range(0, len(x), 256):
            predicted = model(x[start:start+256])
            batch = y[start:start+256]
            loss = torch.nn.functional.mse_loss(predicted[..., :8], batch[..., :8]) + torch.nn.functional.binary_cross_entropy_with_logits(predicted[..., 8], batch[..., 8])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite LSTM loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += float(loss.detach())*len(batch)
        losses.append(total/len(x))
        print(f"LSTM epoch {epoch+1}/{epochs}: loss {losses[-1]:.4f}", flush=True)
    return {"state": model.state_dict(), "inputs": x.shape[-1], "x_mean": x_mean, "x_std": x_std,
            "y_mean": y_mean, "y_std": y_std, "losses": losses, "epochs": epochs}


def lstm_predict(saved, sequences):
    import torch
    torch.set_num_threads(2)
    model = lstm_network(saved["inputs"])
    model.load_state_dict(saved["state"])
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(sequences), 512):
            x = torch.tensor((sequences[start:start+512]-saved["x_mean"])/saved["x_std"], dtype=torch.float32)
            output = model(x)
            output[..., 8] = torch.sigmoid(output[..., 8])
            values = output.numpy()
            values[..., :8] = values[..., :8]*saved["y_std"]+saved["y_mean"]
            batches.append(decode(values))
    return np.concatenate(batches)
