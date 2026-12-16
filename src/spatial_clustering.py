"""Segmentation and morphology analysis of XRF images clusters (small ones)."""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from skimage import measure
from scipy.ndimage import median_filter, gaussian_filter
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import remove_small_objects
from scipy.stats import kruskal

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


def texture_map(img, smooth_sigma=1.0, level_floor=None):
    """
    Relative-contrast map: |smoothed - local median| / local level.

    High values mark compact outliers (small features on quiet background);
    grainy accumulation patches are suppressed by the large local level;
    pixel noise is reduced by smooth_sigma, and the level floor prevents
    quantization explosion on dim maps (division by ~rounding step).
    """
    img = np.clip(img, 0, None).astype(np.float64)
    sm = gaussian_filter(img, smooth_sigma) if smooth_sigma else img
    roughness = np.abs(sm - median_filter(sm, size=5))
    local_level = median_filter(img, size=20)
    if level_floor is None:
        uniq = np.unique(img[img > 0])
        level_floor = float(np.min(np.diff(uniq))) if uniq.size > 1 else 0.01
    local_level = np.maximum(local_level, 2 * level_floor)
    return roughness / local_level

def _to_feat(img, use_log):
    """Clip negatives (fit artifacts) and optionally log-transform."""
    img = np.clip(img, 0, None)
    return np.log1p(img) if use_log else img

def segment_element(img, use_log=False, min_area=1,
                    low_pct=95.0, high_pct=98.0,
                    tex_pct=99.0, min_size=3, smooth_sigma=1.0):
    """Segment clusters in one element map."""
    feat = _to_feat(img, use_log)
    lo, hi = np.percentile(feat, [low_pct, high_pct])
    if hi > lo:
        exist = apply_hysteresis_threshold(feat, lo, hi)
    else:
        exist = np.zeros(img.shape, dtype=bool)
    exist = remove_small_objects(exist, min_area)

    tex = texture_map(img, smooth_sigma)
    seed_thr = np.percentile(tex, tex_pct)
    seed = tex > seed_thr

    mask = remove_small_objects(seed & exist, min_size=min_size)
    return {'mask': mask,
            'thresholds': {'low': float(lo), 'high': float(hi),
                           'tex_seed': float(seed_thr)}}

def _draw_filtered_labels(labels, df, label_col = 'label'):
    """Zero out label IDs not present in df."""
    mask = np.isin(labels, df[label_col])
    filtered = np.zeros_like(labels)
    filtered[mask] = labels[mask]
    return filtered

def _compute_region_properties(segmented, intensity, min_area,
                               extra_properties=()):
    """Label connected components and build a regionprops table. Intensity stats are measured on the original image."""
    base_props = ('label', 'area', 'mean_intensity', 'centroid')
    all_props = base_props + tuple(
        p for p in extra_properties if p not in base_props
    )

    labels = measure.label(segmented, connectivity=2)
    props = measure.regionprops_table(labels, intensity, properties=all_props)
    df = pd.DataFrame(props)
    df_filtered = df[df['area'] > min_area].reset_index(drop=True)
    labels = _draw_filtered_labels(labels, df_filtered) if min_area>0 else labels
    return labels, df_filtered

def segment_sample_clusters(maps, elements, n_jobs=1,
                              use_log=False, min_area=1,
                              low_pct=95.0, high_pct=98.0,
                              tex_pct=99.0, min_size=3, smooth_sigma=1.0,
                              extra_properties=('eccentricity', 'solidity',
                                                 'extent')):
    """Segment clusters for every element in a sample."""
    els = [e for e in elements if e in maps]
    kw = dict(use_log=use_log, min_area=min_area, low_pct=low_pct,
              high_pct=high_pct, tex_pct=tex_pct, min_size=min_size,
              smooth_sigma=smooth_sigma)

    if n_jobs != 1 and HAS_JOBLIB:
        results = Parallel(n_jobs=n_jobs, batch_size='auto')(
            delayed(segment_element)(maps[e], **kw) for e in els)
    else:
        results = [segment_element(maps[e], **kw) for e in els]

    masks, labels, thresholds = {}, {}, {}
    rows = []
    for el, res in zip(els, results):
        mask = res['mask']
        intensity_masked = np.zeros(mask.shape, dtype=np.uint8)
        intensity_masked[mask] = maps[el][mask]
        masks[el] = intensity_masked

        binary = np.zeros(mask.shape, dtype=np.uint8)
        binary[mask] = 1
        labels[el], df = _compute_region_properties(
            binary, maps[el], min_area=min_area,
            extra_properties=extra_properties)
        df['Element'] = el
        rows.append(df)
        thresholds[el] = res['thresholds']

    regions = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return masks, labels, regions, thresholds

def segment_sample_batch(maps_batch, elements, n_jobs=-1, **kw):
    """Segment clusters across multiple samples."""
    tasks = [(s, e) for s in maps_batch
             for e in elements if e in maps_batch[s]]
    if n_jobs != 1 and HAS_JOBLIB:
        results = Parallel(n_jobs=n_jobs, batch_size='auto')(
            delayed(segment_element)(maps_batch[s][e], **kw)
            for s, e in tasks)
    else:
        results = [segment_element(maps_batch[s][e], **kw)
                   for s, e in tasks]
    return {s: {e: r['mask'] for (s2, e), r in zip(tasks, results) if s2 == s}
            for s in maps_batch}

def plot_morphology_overviews(full_df):
    """Scatter plots of area, intensity, eccentricity, solidity, extent per element.
    Also prints a per-element summary table and returns it."""
    # Size vs. Intensity
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=full_df, x='mean_intensity', y='area', 
                     hue='Element', style='Element', s=40, alpha=0.7)
    plt.title("Mineral Size vs. Concentration", fontsize=14)
    plt.xlabel("Mean Intensity (Normalized)")
    plt.ylabel("Area (pixels)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()

    # Solidity vs. Eccentricity (texture profile)
    if 'eccentricity' in full_df.columns and 'solidity' in full_df.columns:
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=full_df, x='eccentricity', y='solidity', 
                         hue='Element', style='Element', s=40, alpha=0.7)
        
        # Add a reference line for "Perfectly Circular/Solid" (0, 1)
        plt.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)
        plt.axvline(x=0.0, color='gray', linestyle='--', alpha=0.3)
        
        plt.title("Texture Profile: Compactness vs. Elongation", fontsize=14)
        plt.xlabel("Eccentricity (0=Circle, 1=Line)")
        plt.ylabel("Solidity (1=Solid, <1=Porous/Jagged)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.show()
    else:
        print("Warning: 'eccentricity' or 'solidity' missing from data.")

    # Extent vs. Area (complexity profile)
    if 'extent' in full_df.columns:
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=full_df, x='area', y='extent', 
                         hue='Element', style='Element', s=40, alpha=0.7)
        plt.title("Complexity Profile: Extent vs. Area", fontsize=14)
        plt.xlabel("Area (pixels)")
        plt.ylabel("Extent (Fraction of Bounding Box)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.show()

    # Summary table
    summary = full_df.groupby('Element').agg({
        'area': ['mean', 'std'],
        'mean_intensity': ['mean', 'std'],
        'eccentricity': ['mean'],
        'solidity': ['mean'],
        'extent': ['mean']
    }).reset_index()
    
    print("\nMorphological Summary Table:")
    print(summary)
    return summary

def plot_morphology_fingerprint(full_df):
    """Averaged per-element fingerprint: one point per element in texture and
    intensity/size quadrants (removes the hairball, shows archetypes)"""
    df_summary = full_df.groupby('Element').agg(
        Mean_Solidity=('solidity', 'mean'),
        Mean_Eccentricity=('eccentricity', 'mean'),
        Mean_Area=('area', 'mean'),
        Mean_Intensity=('mean_intensity', 'mean'),
    ).reset_index()
 
    # Texture quadrant
    plt.figure(figsize=(8, 8))
    sns.scatterplot(data=df_summary, x='Mean_Eccentricity', y='Mean_Solidity',
                     hue='Element', s=100, style='Element', palette='viridis', alpha=0.8)
    for _, row in df_summary.iterrows():  # iterrows instead of positional indexing — safer if index isn't a clean range
        plt.text(row['Mean_Eccentricity'] - 0.002, row['Mean_Solidity'] + 0.003,
                  row['Element'], fontsize=10)
    plt.title("Morphological Fingerprints: Texture Quadrant", fontsize=14)
    plt.xlabel("Average Eccentricity (0=Round, 1=Linear)", fontsize=12)
    plt.ylabel("Average Solidity (1=Compact, <1=Porous)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Intensity/Size quadrant
    plt.figure(figsize=(8, 8))
    sns.scatterplot(data=df_summary, x='Mean_Area', y='Mean_Intensity',
                     hue='Element', s=100, style='Element', palette='viridis', alpha=0.8)
    for _, row in df_summary.iterrows():  # iterrows instead of positional indexing — safer if index isn't a clean range
        plt.text(row['Mean_Area'] - 0.002, row['Mean_Intensity'] + 0.003,
                  row['Element'], fontsize=10)
    plt.title("Morphological Fingerprints: Intensity compactness", fontsize=14)
    plt.xlabel("Average Area", fontsize=12)
    plt.ylabel("Average Intensity", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()    
    return df_summary

def test_morphology_significance(full_df, feature='area'):
    """Kruskal-Wallis test on a morphology feature across elements (non-parametric, handles skewed distributions)."""
    groups = [g[feature].values for _, g in full_df.groupby('Element') if len(g) >= 2]
    if len(groups) < 2:
        print(f"Not enough elements with >=2 regions to test '{feature}'.")
        return None
    stat, p = kruskal(*groups)
    print(f"Kruskal-Wallis on '{feature}' across elements: H={stat:.2f}, p={p:.4g}")
    return stat, p
