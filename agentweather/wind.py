"""Direct +24h wind direction estimator for squared circular error."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


class AngularRidge:
    """Estimate four circular moments, then minimize expected squared angular error."""

    def fit(self, features, direction_degrees):
        self.orders = np.arange(1, 5)
        phases = np.deg2rad(np.asarray(direction_degrees))[:, None] * self.orders
        targets = np.column_stack([np.cos(phases), np.sin(phases)])
        self.regression = make_pipeline(StandardScaler(), Ridge(alpha=10))
        with threadpool_limits(limits=1):
            self.regression.fit(features, targets)
        return self

    def predict(self, features):
        grid = np.arange(360)
        phases = self.orders[:, None] * np.deg2rad(grid)
        # Fourier coefficients of squared wrapped distance on [-pi, pi].
        weights = (4 * (-1.)**self.orders / self.orders**2)[:, None]
        basis = np.vstack([weights*np.cos(phases), weights*np.sin(phases)])
        with threadpool_limits(limits=1):
            moments = self.regression.predict(features)
            return grid[np.argmin(moments @ basis, axis=1)]

def flow_features(features):
    """Past wind velocity, persistence and season-dependent circulation at issue time."""
    x = features.copy()
    speed = x["wind_speed_10m_now"]
    for axis in ("sin", "cos"):
        unit = x["wind_direction_"+axis+"_now"]
        velocity = speed * unit
        prefix = "flow_"+axis
        x[prefix] = velocity
        for hours in (6, 24, 72):
            mean = velocity.rolling(hours, min_periods=hours).mean()
            x[f"{prefix}_{hours}h"] = mean
            if hours == 24:
                for component in ("sin", "cos"):
                    x[f"{prefix}_season_{component}"] = mean*x["issue_month_"+component]
    return x


class FlowRidge:
    def fit(self, features, degrees):
        radians = np.deg2rad(degrees)
        self.regression = make_pipeline(StandardScaler(), Ridge(alpha=100))
        with threadpool_limits(limits=1):
            self.regression.fit(features, np.column_stack([np.sin(radians),np.cos(radians)]))
        return self

    def predict(self, features):
        with threadpool_limits(limits=1):
            xy = self.regression.predict(features)
        return np.rad2deg(np.arctan2(xy[:,0],xy[:,1])) % 360

class WindTrajectory:
    """Forecast 24 horizontal wind vectors, then recover their compass bearings."""

    def fit(self, features, directions, speeds):
        angles = np.deg2rad(directions)
        components = np.concatenate([speeds * np.sin(angles), speeds * np.cos(angles)], axis=1)
        self.regression = make_pipeline(StandardScaler(), Ridge(alpha=100))
        with threadpool_limits(limits=1):
            self.regression.fit(features, components)
        return self

    def predict(self, features):
        with threadpool_limits(limits=1):
            east, north = np.split(self.regression.predict(features), 2, axis=1)
        return np.rad2deg(np.arctan2(east, north)) % 360

def blend_bearings(first, second):
    """Midpoint along the short arc; keep the first forecast for opposing bearings."""
    arc = (second - first + 180) % 360 - 180
    return np.where(np.isclose(abs(arc), 180), first, (first + arc / 2) % 360)
