import tifffile
import numpy as np
from scipy.signal import savgol_filter

# Channel mappings per gene folder
CHANNEL_MAP = {
    "eve":    0,
    "eveint": 1,
}

COLORS = {
    "eve":    "purple",
    "eveint": (0.7, 0.5, 1.0),
}

GENE_ORDER = ["eve", "eveint"]


def extract_profile(channel_data):
    """
    Given a 2D array (H x W), extract the mean of nonzero pixels per column,
    then normalize x to [0,1] and intensity to [0,1].
    Returns (x_norm, y_norm) as numpy arrays, or (None, None) if empty.
    """
    x_vals = []
    mean_profile = []

    for x in range(channel_data.shape[1]):
        column = channel_data[:, x]
        nonzero = column[column > 0]
        if len(nonzero) > 0:
            x_vals.append(x)
            mean_profile.append(nonzero.mean())

    if len(x_vals) < 2:
        return None, None

    x_arr = np.array(x_vals, dtype=float)
    y_arr = np.array(mean_profile, dtype=float)

    # Shift x so first nonzero pixel is 0, then normalize to [0,1]
    x_arr -= x_arr[0]
    x_norm = x_arr / x_arr[-1] if x_arr[-1] > 0 else x_arr

    # Normalize intensity to [0,1]
    y_min, y_max = y_arr.min(), y_arr.max()
    y_norm = (y_arr - y_min) / (y_max - y_min) if y_max > y_min else np.zeros_like(y_arr)

    return x_norm, y_norm

def load_embryo(tiff_path):
    data = tifffile.imread(tiff_path)
    if data.ndim == 3 and data.shape[2] <= 4 and data.shape[0] > 4:
        data = np.transpose(data, (2, 0, 1))

    result = {}
    for gene, ch_idx in CHANNEL_MAP.items():
        if ch_idx >= data.shape[0]:
            continue
        channel = data[ch_idx].astype(float)
        x, y = extract_profile(channel)
        if x is not None:
            result[gene] = {"x": x, "y": y}
    return result

def smooth_signal(y, frac=0.1, polyorder=3):
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 5:
        return y
    window_length = int(max(polyorder + 2, (n * frac) // 2 * 2 + 1))
    window_length = min(window_length, n if n % 2 == 1 else n - 1)
    return savgol_filter(y, window_length=window_length, polyorder=polyorder)