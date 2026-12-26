"""IE 423 Fall 2026 - group 01 - control charts on fabric frames (version 2.1).

Every step is a method from the course (MT2 formula sheet section in brackets).

1. Measurement. Gray value Y = 0.299 R + 0.587 G + 0.114 B of every pixel.

2. Autocorrelation [9]. The camera reads a frame row by row, and the weave makes a pixel depend on
   the pixels just before it in its row. We fit an AR(p) model along each row, in reading order,
     Y_t = c + phi_1 Y_{t-1} + ... + phi_p Y_{t-p} + e_t ,   p = 6,
   by least squares on the frame in hand (every piece of cloth has its own weave), refitted once
   without residuals beyond 3 s_e. We chart the residuals e_t.

3. Subgroups and charts [1, 6]. Five moving-window charts, one subgroup centred on every pixel:
     S  : ln s^2 of e in a 7 x 7 window          (dispersion chart: dots, lumps, snags, smudges)
     XM : mean of Y in an 11 x 11 window         (moving-average chart: holes, small blobs)
     XL : mean of Y in a 25 x 25 window          (moving-average chart: stains, soft patches)
     LH : mean of e over a 3 x 31 stretch of rows    (horizontal lines, rows of dots)
     LV : mean of e over a 31 x 3 stretch of columns (vertical lines)

4. Standardised charts [8]. Each frame is a different piece of cloth, like a different part in a
   short production run, so each chart is standardised with the frame's own centre and spread:
   z = (T - mean) / sd, the mean and sd revised twice without points beyond 3 sd (trial limits).

5. Frame edges [6]. Like the first points of a moving-average chart, a window at the frame border (or
   next to the first p pixels of a row, which have no AR residual) holds only k < n observations. It
   averages only those, and since its spread is sigma / sqrt(k), its z is scaled by sqrt(k / n).
   Windows with fewer than n / 4 observations are not charted.

6. Limits from the clean frames [4, 2]. The frame is declared defective if any of the five charts
   signals anywhere, so we control the frame-level false-alarm rate ALPHA = 0.05 with the rule for
   m independent rules, ALPHA = 1 - prod(1 - alpha_c)  =>  alpha_c = 1 - 0.95^(1/5) = 0.0102.
   For every frame labelled "no defect" we record M_c = max |z| of chart c. ln M_c is treated as an
   individuals observation, and the limit is a one-sided prediction limit for one new clean frame,
   L_c = exp( mean(ln M) + t_{alpha_c, m-1} * sqrt(1 + 1/m) * sd(ln M) ), m = number of clean frames
   (it tends to Z = 2.32 as m grows).

7. Flags [warning and action limits]. A pixel signals when |z| > L_c (action limit). Pixels next to a
   signal (within the chart's window) are flagged while |z| stays beyond the warning limit
   W_c = (2/3) L_c, the same ratio as 2-sigma warning to 3-sigma action limits, so the flagged area
   follows the defect. A line chart's flag is kept only where the pixel's own 3 x 3 residual subgroup
   is also beyond a 2-sigma warning level (same sign), so it stays on the line. The frame's matrix is
   the union over the five charts.
"""
import numpy as np
from scipy import ndimage as ndi
from statistics import NormalDist
from scipy.stats import t as stats_t

ALPHA_FRAME = 0.05          # designed probability of declaring a clean frame defective (ARL0 = 20 frames)
P_AR = 6                    # AR order along a row
WARN_RATIO = 2.0 / 3.0      # warning limit / action limit
MIN_SHARE = 0.25            # a window is charted only if it holds at least 1/4 of its pixels
LOCAL_WARN = 2.0            # 2-sigma warning level on the 3 x 3 residual subgroup (line charts only)
# chart name: (input, window rows, window cols)
CHARTS = {
    "S":  ("lnvar", 7, 7),
    "XM": ("gray", 11, 11),
    "XL": ("gray", 25, 25),
    "LH": ("resid", 3, 31),
    "LV": ("resid", 31, 3),
}
ALPHA_CHART = 1.0 - (1.0 - ALPHA_FRAME) ** (1.0 / len(CHARTS))
Z_CHART = NormalDist().inv_cdf(1.0 - ALPHA_CHART)        # one-sided, = 2.32

_limits = None


def gray(frame):
    rgb = frame.astype(float)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def row_ar_residual(g, p=P_AR):
    """Residuals of an AR(p) model fitted along the rows (camera reading order).

    The first p pixels of a row have no p predecessors, so (as for any AR model) they get no residual:
    they are returned as 0 and marked invalid in the second output.
    """
    H, W = g.shape
    lags = np.stack([g[:, p - i:W - i] for i in range(1, p + 1)], axis=-1).reshape(-1, p)
    X = np.column_stack([np.ones(len(lags)), lags])
    y = g[:, p:].ravel()
    coef = np.linalg.lstsq(X[::4], y[::4], rcond=None)[0]
    e = y - X @ coef
    keep = np.abs(e - e.mean()) < 3 * e.std()                    # refit without outlying residuals
    coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    res = np.zeros((H, W))
    res[:, p:] = (y - X @ coef).reshape(H, W - p)
    valid = np.zeros((H, W), dtype=bool)
    valid[:, p:] = True
    return res, valid


def window_mean(x, valid, h, w):
    """Mean of the valid pixels in an h x w window around every pixel, and how many there were (k).

    At the frame border (and next to invalid pixels) the window holds fewer than n = h*w observations,
    like the first w-1 points of a moving-average chart.
    """
    v = valid.astype(float)
    total = ndi.uniform_filter(x * v, (h, w), mode="constant")
    count = ndi.uniform_filter(v, (h, w), mode="constant")
    k = count * h * w
    return total / np.maximum(count, 1e-12), np.maximum(k, 1e-9)


def standardise(stat, k, n):
    """Standardised chart value z = (stat - centre) / (spread * sqrt(n / k)).

    Centre and spread are estimated on the full windows (k = n) and revised twice without points beyond
    3 sd, like trial limits. A window with only k < n observations has spread sigma / sqrt(k) instead of
    sigma / sqrt(n), the same widening as the moving-average chart's limits 3 sigma / sqrt(n i), i < w.
    """
    full = k >= n - 0.5
    m = stat[full]
    mu, sd = m.mean(), m.std()
    for _ in range(2):
        inside = np.abs(m - mu) < 3 * sd
        mu, sd = m[inside].mean(), m[inside].std()
    z = (stat - mu) / (sd * np.sqrt(n / k))
    z[k < MIN_SHARE * n] = 0.0          # too few observations: not charted (like an MA before it fills)
    return z


def z_maps(frame):
    g = gray(frame)
    e, valid = row_ar_residual(g)
    every = np.ones_like(valid)
    m3, k3 = window_mean(e, valid, 3, 3)
    maps = {"local": standardise(m3, k3, 9)}                        # 3 x 3 residual subgroup
    for name, (kind, h, w) in CHARTS.items():
        if kind == "lnvar":
            ms, k = window_mean(e * e, valid, h, w)
            stat = np.log(ms + 1e-6)
        elif kind == "resid":
            stat, k = window_mean(e, valid, h, w)
        else:
            stat, k = window_mean(g, every, h, w)
        maps[name] = standardise(stat, k, h * w)
    return maps


def fit_limits(known_frames, known_labels):
    """Phase I: action limit of every chart from the frames labelled 'no defect'."""
    good = [n for n, lab in known_labels.items() if lab == "no defect" and n in known_frames]
    maxima = {c: [] for c in CHARTS}
    for n in good:
        maps = z_maps(known_frames[n])
        for c in CHARTS:
            z = maps[c]
            maxima[c].append(np.abs(z).max())
    limits = {}
    for c, values in maxima.items():
        x = np.log(np.array(values))
        m = len(x)
        # prediction limit for one new clean frame: mean and sd are estimated from m frames, so the
        # t quantile with m-1 df and the factor sqrt(1 + 1/m) replace Z (they tend to Z as m grows)
        k = stats_t.ppf(1.0 - ALPHA_CHART, m - 1) * np.sqrt(1.0 + 1.0 / m)
        limits[c] = float(np.exp(x.mean() + k * x.std(ddof=1)))
    return limits


def flag(z, L, h, w):
    """Action limit L starts a signal; pixels within the window keep it while |z| >= (2/3) L."""
    out = np.zeros(z.shape, dtype=bool)
    for sz in (z, -z):
        action = sz > L
        if action.any():
            # is there at least one action signal in the h x w window around the pixel?
            # (moving-window count of signals > 0, the same moving window as the chart itself)
            near = ndi.uniform_filter(action.astype(float), (h, w), mode="constant") > 0.5 / (h * w)
            out |= near & (sz >= WARN_RATIO * L)
    return out


def run(known_frames, known_labels, unseen_frame):
    global _limits
    if _limits is None:
        _limits = fit_limits(known_frames, known_labels)
    maps = z_maps(unseen_frame)
    mask = np.zeros((256, 256), dtype=bool)
    for c, (kind, h, w) in CHARTS.items():
        f = flag(maps[c], _limits[c], h, w)
        if kind == "resid":
            # a line chart averages 31 pixels; keep only the pixels whose own 3 x 3 residual subgroup is
            # also beyond a 2-sigma warning level, with the same sign as the line chart, so the flag
            # stays on the line instead of smearing along the window
            f &= (np.sign(maps["local"]) == np.sign(maps[c])) & (np.abs(maps["local"]) >= LOCAL_WARN)
        mask |= f
    return mask.astype(int)
