import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from skimage import filters, measure
from scipy.ndimage import median_filter, gaussian_filter
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import remove_small_objects
from scipy.stats import kruskal

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


#Texture maps
def texture_map(img, smooth_sigma=1.0, level_floor=None):
    """
    Relative-contrast map: |smoothed - med5| / local level.

    Cluster on quiet background  -> high (compact outlier, small level)
    Grainy accumulation patch     -> suppressed (large local level)
    Pixel noise                   -> reduced by smooth_sigma; the level
                                    floor stops the quantization explosion
                                    on dim maps (division by ~rounding step).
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

#Per element processing
def segment_element(img, use_log=False, min_area=1,
                    low_pct=95.0, high_pct=98.0,
                    tex_pct=99.0, min_size=3, smooth_sigma=1.0):
    """
    Full per-element pipeline. Pure: image in, dict out.
    This is the unit of parallelism — no globals, no RNG, deterministic.

    Returns {'mask': bool array,
             'thresholds': {'low', 'high' (hysteresis, feature space),
                            'tex_seed' (texture percentile value)}}
    """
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

def build_segmented_image(shape, mask):
    """Binary uint8 image from a boolean mask (1 = foreground)."""
    seg = np.zeros(shape, dtype=np.uint8)
    seg[mask] = 1
    return seg

def draw_filtered_labels(labels, df, label_col = 'label'):
    """Zero out label IDs not present in df (survives df filtering)."""
    mask = np.isin(labels, df[label_col])
    filtered = np.zeros_like(labels)
    filtered[mask] = labels[mask]
    return filtered

def compute_region_properties(segmented, intensity, min_area,
                               extra_properties=()):
    """
    Connected components + regionprops table.
    (segmented: binary uint8, 1 = cluster. intensity: raw map —
    mean_intensity is measured on the ORIGINAL values, not on features.)
    """
    base_props = ('label', 'area', 'mean_intensity', 'centroid')
    all_props = base_props + tuple(
        p for p in extra_properties if p not in base_props
    )

    labels = measure.label(segmented, connectivity=2)
    props = measure.regionprops_table(labels, intensity, properties=all_props)
    df = pd.DataFrame(props)
    df_filtered = df[df['area'] > min_area].reset_index(drop=True)
    labels = draw_filtered_labels(labels, df_filtered) if min_area>0 else labels
    return labels, df_filtered


# Main functions
def segment_elements_clusters(maps, elements, n_jobs=1,
                              use_log=False, min_area=1,
                              low_pct=95.0, high_pct=98.0,
                              tex_pct=99.0, min_size=3, smooth_sigma=1.0,
                              extra_properties=('eccentricity', 'solidity',
                                                 'extent')):
    """
    Segment clusters for every element.

    n_jobs : 1 -> sequential loop (always works, easiest to debug).
             >1 or -1 -> joblib across elements (all cores if -1).
             Falls back to sequential automatically if joblib is missing.

    Returns
    -------
    masks      : dict el -> uint8 binary image (1 = cluster)
    labels     : dict el -> int label image (components after area filter)
    dataframes : dict el -> regionprops table (one row per cluster)
    thresholds : dict el -> the actual cut values used (QC record)
    """
    els = [e for e in elements if e in maps]
    kw = dict(use_log=use_log, min_area=min_area, low_pct=low_pct,
              high_pct=high_pct, tex_pct=tex_pct, min_size=min_size,
              smooth_sigma=smooth_sigma)

    if n_jobs != 1 and HAS_JOBLIB:
        results = Parallel(n_jobs=n_jobs, batch_size='auto')(
            delayed(segment_element)(maps[e], **kw) for e in els)
    else:
        results = [segment_element(maps[e], **kw) for e in els]

    masks, labels, dataframes, thresholds = {}, {}, {}, {}
    for el, res in zip(els, results):
        mask = res['mask']
        binary = np.zeros(mask.shape, dtype=np.uint8)
        binary[mask] = maps[el][mask]
        masks[el] = binary
        binary[mask] = 1
        labels[el], dataframes[el] = compute_region_properties(
            binary, maps[el], min_area=min_area,
            extra_properties=extra_properties)
        thresholds[el] = res['thresholds']
    return masks, labels, dataframes, thresholds

def segment_samples_parallel(maps_batch, elements, n_jobs=-1, **kw):
    """
    Batch version: parallel over (sample, element) tasks — one pool,
    full core utilisation, results nested as {sample: {element: ...}}.
    The most efficient granularity for multi-sample batches.
    """
    tasks = [(s, e) for s in maps_batch
             for e in elements if e in maps_batch[s]]
    if n_jobs != 1 and HAS_JOBLIB:
        results = Parallel(n_jobs=n_jobs, batch_size='auto')(
            delayed(segment_element)(maps_batch[s][e], **kw)
            for s, e in tasks)
    else:
        results = [segment_element(maps_batch[s][e], **kw)
                   for s, e in tasks]
    return {s: dict(zip([e for s2, e in tasks if s2 == s],
                        [m for (s2, e), r in zip(tasks, results)
                         if s2 == s]['mask'] if False else
                        [r['mask'] for (s2, e), r in zip(tasks, results)
                         if s2 == s]))
            for s in maps_batch}

#Morphology analysis
def analyze_morphology(region_dict, min_cluster_area=5):
    """
    Extracts and plots comprehensive shape characteristics for all elements.
    Includes Area, Intensity, Eccentricity, Solidity, and Extent.
    """
    all_data = []
    
    for element, df in region_dict.items():
        # Filter out tiny noise for consistency (min_area = 10)
        df_filtered = df[df['area'] >= min_cluster_area].copy()
        df_filtered['Element'] = element
        all_data.append(df_filtered)

    # Combine into one large DataFrame
    full_df = pd.concat(all_data, ignore_index=True)
    return full_df

def plot_morphology_data(full_df):
    # --- Plot 1: Size vs. Intensity (The "Concentration" Plot) ---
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

    # --- Plot 2: Solidity vs. Eccentricity (The "Texture" Plot) ---
    # This is the most important plot for your paper.
    # Low Eccentricity + High Solidity = Compact Granules (e.g. Sulfides)
    # High Eccentricity + Low Solidity = Veins or Cracks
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

    # --- Plot 3: Extent vs. Area (The "Complexity" Plot) ---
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

    # --- Summary Table ---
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
    """
    Collapse every element's regions into ONE averaged "fingerprint" point
    per element (removes the hairball, shows the archetypes).
    Takes the already-filtered full_df from analyze_morphology() directly,
    rather than re-filtering region_dict from scratch.
    """
    df_summary = full_df.groupby('Element').agg(
        Mean_Solidity=('solidity', 'mean'),
        Mean_Eccentricity=('eccentricity', 'mean'),
        Mean_Area=('area', 'mean'),
        Mean_Intensity=('mean_intensity', 'mean'),
    ).reset_index()
 
    # --- Plot 1: Texture quadrant ---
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

# --- Plot 2: Intensity/Size quadrant ---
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
 
    # --- Plot 2: Comparative bar chart ---
    #df_summary.set_index('Element')[['Mean_Area']].plot(kind='bar', figsize=(12, 6), color='teal')
    #plt.title("Average Size & Concentration per Element", fontsize=14)
    #plt.ylabel("Value")
    #plt.xticks(rotation=45)
    #plt.tight_layout()
    #plt.show()
 
    return df_summary
 
 
def morphology_significance_test(full_df, feature='area'):
    """
    Kruskal-Wallis test: are `feature` distributions significantly
    different across elements, or could the visual "fingerprint"
    differences plausibly be noise? (Kruskal-Wallis rather than ANOVA
    since area/eccentricity distributions are typically not normal.)
    """
    groups = [g[feature].values for _, g in full_df.groupby('Element') if len(g) >= 2]
    if len(groups) < 2:
        print(f"Not enough elements with >=2 regions to test '{feature}'.")
        return None
    stat, p = kruskal(*groups)
    print(f"Kruskal-Wallis on '{feature}' across elements: H={stat:.2f}, p={p:.4g}")
    return stat, p
