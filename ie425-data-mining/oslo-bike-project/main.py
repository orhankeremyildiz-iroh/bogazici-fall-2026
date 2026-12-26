"""IE425 term project - v3: v1 base forecast x a learned weather/season correction.

    yhat_d = v1_d * exp( f(x_d) )

v1  (unchanged): geometric blend of (a) b21_{d-1} x median same-weekday ratio and
    (b) B1 x median B1 correction, both from the same season in the past 4 years.
f   : Ridge regression (standardised features, alpha=10) trained on the log-error of v1,
      z_t = log(y_t / v1_t), for every day t from 2020-05 to d-2 (all 5 clusters pooled,
      public holidays and the day after them left out). v1_t is rebuilt for each past day with
      only the data that would have been known at that day's origin.
x   : forecast weather for d (06-21 Oslo rain, rain hours, mean temperature, precipitation at <= 1 C as snow),
      rain of d-1, how unusual b21_{d-1} was, weekend/Monday, cluster, day of year, and (v3) how rainy
      the days behind v1's B1 part were: the 4 same weekdays it averages (rain_lb4) and its 7-day vs
      28-day level window (rain_lvl). A rainy week drags B1 down for the following weeks; these let
      the corrector undo that (Nov 2026: B1 stayed low for a week after the 12 Nov storm).
      Training weather: measured (source="actual") before 2025, archived forecast from 2025
      (the forecast archive starts 2025-01); the target day always uses the forecast.
If the weather or the correction is unavailable, the forecast falls back to v1.
"""
import warnings
import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import helper

warnings.filterwarnings("ignore")

ALPHA, HALF_WIDTH, N_YEARS = 0.5, 14, 4               # v1, tuned on 2022-2024
RIDGE_ALPHA = 10.0                                    # corrector
CORR_CLIP = (-0.9, 0.4)                               # never move v1 by more than x0.41 .. x1.49
TRAIN_FROM = pd.Timestamp("2020-05-01")
FORECAST_FROM = pd.Timestamp("2025-01-01")
CLOSED = (pd.Timestamp("2019-12-01"), pd.Timestamp("2020-03-31"))
CL = [1, 2, 3, 4, 5]

# Weather requests (read as text before the run; must stay literals). Same 5 cluster centres.
WEATHER_FORECAST = {
    "latitude":  [59.91475, 59.91797, 59.93576, 59.9348, 59.9189],
    "longitude": [10.7443, 10.78255, 10.76022, 10.7232, 10.6955],
    "hourly": ["precipitation", "temperature_2m"],
    "start_date": "2025-01-01",
    "source": "forecast",
}
WEATHER_ACTUAL = {
    "latitude":  [59.91475, 59.91797, 59.93576, 59.9348, 59.9189],
    "longitude": [10.7443, 10.78255, 10.76022, 10.7232, 10.6955],
    "hourly": ["precipitation", "temperature_2m"],
    "start_date": "2019-03-01",
    "source": "actual",
}
WX = ["rain", "rain_hours", "temp", "snow"]
FEATS = ["log_rain", "heavy", "rain_hours", "rain_prev", "rain_diff", "temp", "frost", "snowy",
         "b21_gap", "wkend", "mon", "c1", "c2", "c3", "c4", "c5", "doy_s", "doy_c",
         "rain_lb4", "rain_lvl"]


# ----------------------------------------------------------------------------- data
def _clusters(d):
    """helper.cluster_daily()/cluster_before21() give {date: {cluster: arrivals}} -> date x 1..5 frame."""
    df = pd.DataFrame(d).T
    df.index = pd.to_datetime(df.index)
    df.columns = [int(c) for c in df.columns]
    return df[CL].astype(float).sort_index()


def _wx_daily(res):
    """Hourly series (UTC) for the 5 points -> one Oslo-day table: 06:00-21:59 Oslo rain/snow sums,
    mean temperature and hours with rain > 0.2 mm, averaged over the points."""
    res = res if isinstance(res, list) else [res]
    h = pd.concat([pd.DataFrame(r["hourly"]) for r in res])
    h["time"] = pd.to_datetime(h["time"], utc=True).dt.tz_convert("Europe/Oslo").dt.tz_localize(None)
    h = h.groupby("time")[["precipitation", "temperature_2m"]].mean()
    hr = h.index.hour
    h = h[(hr >= 6) & (hr <= 21)]
    day = h.index.normalize()
    # Snow = precipitation in hours at <= 1 C. The forecast runs published just before the origin
    # carry no `snowfall` values, so snow is derived the same way for training and target days.
    h["snow"] = h.precipitation.where(h.temperature_2m <= 1.0, 0.0)
    g = h.groupby(day)
    out = pd.DataFrame({"rain": g.precipitation.sum(min_count=1), "snow": g.snow.sum(min_count=1),
                        "temp": g.temperature_2m.mean(),
                        "rain_hours": (h.precipitation > 0.2).groupby(day).sum().astype(float)})
    return out[g.size() >= 12]                        # drop days with too few hours


def _weather():
    """Training/target weather: actual before 2025, forecast from 2025. None if no forecast."""
    try:
        fc = _wx_daily(helper.weather(**WEATHER_FORECAST))
        print("forecast weather: %s -> %s" % (fc.index.min().date(), fc.index.max().date()))
    except Exception as e:
        print("forecast weather not available:", repr(e)[:200])
        return None
    try:
        ac = _wx_daily(helper.weather(**WEATHER_ACTUAL))
        print("actual weather:   %s -> %s" % (ac.index.min().date(), ac.index.max().date()))
        ac = ac[ac.index < FORECAST_FROM]
    except Exception as e:
        print("actual weather not available (training on 2025+ only):", repr(e)[:200])
        ac = fc.iloc[:0]
    w = pd.concat([ac, fc[fc.index >= FORECAST_FROM]]).sort_index()
    w = w[~w.index.duplicated(keep="last")].asfreq("D")
    w["rain_prev"] = w.rain.shift(1)
    # rain over the days behind v1's B1 part (known at the origin): the same weekday 1-4 weeks back,
    # and the 7-day (t-8..t-2) vs 28-day (t-29..t-2) level window
    lr = np.log1p(w.rain)
    w["rain_lb4"] = pd.concat([lr.shift(7 * k) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=False)
    w["rain_lvl"] = lr.rolling(7).mean().shift(2) - lr.rolling(28).mean().shift(2)
    return w


def _holidays(years):
    out = set()
    for y in years:
        e = pd.Timestamp(easter(y))
        out |= {e + pd.Timedelta(days=k) for k in (-3, -2, 0, 1, 39, 49, 50)}
        out |= {pd.Timestamp("%d-%s" % (y, md)) for md in ("01-01", "05-01", "05-17", "12-24", "12-25", "12-26", "12-31")}
    return out


# ----------------------------------------------------------------------------- v1
def _season_mask(index, t):
    m = np.zeros(len(index), bool)
    for y in range(t.year - N_YEARS, t.year):
        c = t - pd.DateOffset(years=t.year - y)          # safe on 29 Feb
        m |= (index >= c - pd.Timedelta(days=HALF_WIDTH)) & (index <= c + pd.Timedelta(days=HALF_WIDTH))
    return m & ~((index >= CLOSED[0]) & (index <= CLOSED[1]))


def _v1_series(full, b21, days):
    """v1 forecast for each day t in `days`, using only full[:t-2] and b21[:t-1] (as at t's origin).
    full is daily up to d-2, b21 daily up to d-1; both are extended to the last day in `days`."""
    end = max(days)
    idx = pd.date_range(full.index.min(), end)
    F = full.reindex(idx)                                       # NaN after d-2
    B = b21.reindex(idx)
    lr = np.log(F / B.shift(1)).replace([np.inf, -np.inf], np.nan)          # y_t / b21_{t-1}
    b1 = (sum(F.shift(7 * k) for k in (1, 2, 3, 4)) / 4) * (F.rolling(7).mean().shift(2) / F.rolling(28).mean().shift(2))
    lb = np.log(F / b1).replace([np.inf, -np.inf], np.nan)
    dow = idx.dayofweek
    out = {}
    for t in days:
        m = _season_mask(idx, t) & (idx < t - pd.Timedelta(days=1))  # past years only anyway
        r = np.exp(np.nanmedian(lr.values[m & (dow == t.dayofweek)], axis=0))
        c = np.exp(np.nanmedian(lb.values[m], axis=0))
        a = B.loc[t - pd.Timedelta(days=1)].values * r
        b = b1.loc[t].values * c
        ok = np.isfinite(a) & (a > 0) & np.isfinite(b) & (b > 0)
        v = np.where(ok, np.exp(ALPHA * np.log(np.where(ok, a, 1)) + (1 - ALPHA) * np.log(np.where(ok, b, 1))), np.nan)
        v = np.where(~ok & np.isfinite(a) & (a > 0), a, v)
        v = np.where(~ok & ~(np.isfinite(a) & (a > 0)) & np.isfinite(b) & (b > 0), b, v)
        out[t] = (v, np.nan_to_num(b1.loc[t].values))
    return out


# ----------------------------------------------------------------------------- features
def _features(rows, w, gap):
    """rows: DataFrame with date, cluster -> feature matrix (NaN where weather is missing)."""
    X = rows.join(w[WX + ["rain_prev", "rain_lb4", "rain_lvl"]], on="date")
    X["log_rain"] = np.log1p(X.rain)
    X["heavy"] = (X.rain > 3).astype(float)
    X["rain_diff"] = X.rain - X.rain_prev
    X["frost"] = (X.temp < 0).astype(float)
    X["snowy"] = (X.snow > 0.1).astype(float)
    X["b21_gap"] = gap.stack().reindex(list(zip(X.date, X.cluster))).values
    dw = pd.DatetimeIndex(X.date).dayofweek
    X["wkend"] = (dw >= 5).astype(float)
    X["mon"] = (dw == 0).astype(float)
    for k in CL:
        X["c%d" % k] = (X.cluster == k).astype(float)
    doy = pd.DatetimeIndex(X.date).dayofyear
    X["doy_s"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_c"] = np.cos(2 * np.pi * doy / 365.25)
    return X


def _correction(full, b21, d, w):
    """Train the corrector on past v1 errors and return the log-correction for day d (5 values)."""
    hist_days = [t for t in pd.date_range(max(TRAIN_FROM, full.index.min() + pd.Timedelta(days=60)),
                                          d - pd.Timedelta(days=2))]
    v1 = _v1_series(full, b21, hist_days + [d])
    hol = _holidays(range(full.index.min().year, d.year + 1))
    rows = []
    for t in hist_days:
        if t in hol or (t - pd.Timedelta(days=1)) in hol:
            continue
        v, _ = v1[t]
        y = full.loc[t].values
        for k, c in enumerate(CL):
            if np.isfinite(v[k]) and v[k] > 0 and y[k] > 0:
                rows.append((t, c, np.log(y[k] / v[k])))
    tr = pd.DataFrame(rows, columns=["date", "cluster", "z"])
    bb = b21.reindex(pd.date_range(b21.index.min(), d)).fillna(0.0)
    gap = np.log(bb.clip(lower=1) / bb.rolling(28).median().clip(lower=1)).shift(1)   # about b21_{t-1}
    gap.columns = CL
    Xtr = _features(tr, w, gap).dropna(subset=FEATS + ["z"])
    Xd = _features(pd.DataFrame({"date": [d] * 5, "cluster": CL}), w, gap)
    print("corrector: %d training rows (%d days), target-day features complete: %s"
          % (len(Xtr), Xtr.date.nunique(), bool(Xd[FEATS].notna().all().all())))
    if len(Xtr) < 500 or not Xd[FEATS].notna().all().all():
        return None, v1[d][0]
    mdl = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA)).fit(Xtr[FEATS], Xtr.z)
    corr = np.clip(mdl.predict(Xd[FEATS]), *CORR_CLIP)
    print("target-day weather:", {k: round(float(Xd.iloc[0][k]), 2) for k in ["rain", "rain_prev", "rain_hours", "temp", "snow"]})
    return corr, v1[d][0]


# ----------------------------------------------------------------------------- course API
def fit_model():
    d = pd.Timestamp(helper.target_date())
    full = _clusters(helper.cluster_daily())
    b21 = _clusters(helper.cluster_before21())
    full = full[full.index <= d - pd.Timedelta(days=2)].asfreq("D", fill_value=0.0)
    b21 = b21[b21.index <= d - pd.Timedelta(days=1)]
    b21 = b21.reindex(pd.date_range(full.index.min(), d - pd.Timedelta(days=1))).fillna(0.0)

    v1d, b1d = _v1_series(full, b21, [d])[d]
    corr = None
    try:
        w = _weather()
        if w is not None:
            corr, v1chk = _correction(full, b21, d, w)
    except Exception as e:                                     # never let v2 break the forecast
        print("corrector failed, using v1:", repr(e)[:300])
        corr = None
    return {"date": str(d.date()), "v1": v1d, "fallback": b1d,
            "corr": None if corr is None else np.asarray(corr, float)}


def make_forecast(model):
    out = {}
    for k, c in enumerate(CL):
        v = float(model["v1"][k])
        if not (np.isfinite(v) and v > 0):
            v = float(model["fallback"][k])
        if model["corr"] is not None and np.isfinite(model["corr"][k]):
            v = v * float(np.exp(model["corr"][k]))
        out[c] = float(max(v, 0.0)) if np.isfinite(v) else 0.0
    print("make_forecast:", model["date"], "correction:",
          None if model["corr"] is None else np.round(model["corr"], 3).tolist(),
          {c: round(v, 1) for c, v in out.items()})
    return out
