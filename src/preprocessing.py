"""Preprocessing and loading of XRF images."""

import os
import glob
import re
import numpy as np
import tifffile
from scipy import ndimage
from skimage.morphology import white_tophat, disk

def load_element_maps(sample_path, elements):
    """Load one TIFF per element into a dict {element: 2D array}."""
    all_files = glob.glob(os.path.join(sample_path, "*.tif"), recursive=True)
    maps = {}
    for file in all_files:
        match = re.search(r"_w([A-Za-z]+)", file)
        if not match:
            continue
        element_name = match.group(1).strip()
        if element_name in elements:
            maps[element_name] = tifffile.imread(file).astype(float)
    missing = set(elements) - set(maps.keys())
    if missing:
        print(f"Warning: no file found for elements {missing}")
    return maps

def smooth(img, sigma=1.0):
    """Gaussian smoothing to reduce shot noise."""
    return ndimage.gaussian_filter(img, sigma=sigma)

def remove_spatial_background(img, radius=25):
    """Remove slow spatial background trends via white top-hat filter."""
    return white_tophat(img, disk(radius))

def normalize_robust(img, low_pct=65, high_pct=99.9, clip=True):
    """Percentile-normalise to [0, 1]. Clips outliers — use for display or
    when a downstream algorithm requires bounded input."""
    lo, hi = np.percentile(img, [low_pct, high_pct])
    hi = max(hi, lo + 1e-9)
    out = (img - lo) / (hi - lo)
    return np.clip(out, 0, 1) if clip else out

def log_transform(img):
    """ImageJ-style log: log(1+x) normalised to [0, 1] by the image max."""
    max_val = img.max()
    if max_val <= 0:
        return np.zeros_like(img)
    return np.log1p(img) / np.log1p(max_val)