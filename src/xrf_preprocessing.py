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
    """Gaussian smoothing to reduce shot-noise, as in your current code."""
    return ndimage.gaussian_filter(img, sigma=sigma)

def remove_spatial_background(img, radius=25):
    """
    Remove slow spatial background trends (stage drift, substrate
    fluorescence) using a white top-hat filter — the image-domain analogue
    of baseline/background subtraction. `radius` should be bigger than your
    largest real feature of interest but smaller than the whole image.
    """
    return white_tophat(img, disk(radius))

def normalize_robust(img, low_pct=85, high_pct=99.9, clip=True):
    """
    NOTE: kept for backward compatibility / cases where you genuinely need
    data in [0, 1] (e.g. feeding into an algorithm that assumes that range).
    Be aware this PERMANENTLY clips outliers — on skewed XRF intensity
    distributions (mostly low background + a few real hotspots), the 99th
    percentile often sits below your true peaks, so both moderate pixels
    and real hotspots get clamped to the same value of 1.0, and contrast
    between them is destroyed. For display purposes, prefer
    percentile_contrast_limits() below instead, which doesn't touch the data.
    """
    lo, hi = np.percentile(img, [low_pct, high_pct])
    hi = max(hi, lo + 1e-9)
    out = (img - lo) / (hi - lo)
    return np.clip(out, 0, 1) if clip else out


def preprocess_stack(maps, elements, sigma=1.0, bg_radius=25):
    """Run smoothing -> background removal -> normalization for each element."""
    processed = {}
    for el in elements:
        if el not in maps:
            continue
        img = maps[el]
        #img = smooth(img, sigma=sigma)
        img = remove_spatial_background(img, radius=bg_radius)
        #img = img.astype(float) / np.max(img)
        img = normalize_robust(img)
        processed[el] = img
    return processed