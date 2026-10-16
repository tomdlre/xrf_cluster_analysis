import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from skimage import filters, measure
from skimage.filters import threshold_multiotsu
from scipy.stats import kruskal

#Spatial clustering
def log_transform(img, epsilon=None):
    """
    Log-compress pixel intensities before clustering. XRF intensity is
    usually heavily right-skewed (lots of low background, a few genuine
    hotspots); clustering on raw values lets a handful of extreme pixels
    dominate the distance metric, while log-compression keeps faint and
    bright regions both distinguishable to KMeans without hard percentile
    clipping (the same clipping problem we ran into with normalize_robust
    earlier applies here too, so log is the better fit for this step).
    """
    if epsilon is None:
        nonzero = img[img > 0]
        epsilon = float(nonzero.min() * 0.5) if nonzero.size > 0 else 1e-6
    return np.log(img + epsilon)


def segment_element_otsu(img, classes=3, hot_class=None, use_log=False):
    """
    Segment a single element map using multi-level Otsu thresholding.
 
    Parameters
    ----------
    img : 2D array
        A single element's (preprocessed) intensity map.
    classes : int
        Number of intensity classes to split the histogram into (e.g. 3 ->
        background / mid / hot). Unlike the KMeans version, this is set
        directly rather than auto-selected by a clustering-validation
        metric — Otsu doesn't have a natural equivalent of silhouette
        score, and in practice this is usually chosen by domain knowledge
        (how many meaningful intensity tiers you expect) rather than
        optimized automatically.
    hot_class : int or None
        Which class index counts as "the accumulation region" of interest.
        Defaults to the highest class (classes - 1), i.e. the brightest
        tier.
    use_log : bool
        Log-compress intensities before thresholding (recommended — same
        rationale as for the KMeans version: keeps faint and bright
        regions both distinguishable without hard percentile clipping).
 
    Returns
    -------
    label_img : 2D int array, values 0..classes-1
    mask : 2D bool array — the selected "hot" class
    thresholds : 1D array of the classes-1 cut points (in feature space,
        i.e. log-space if use_log=True)
    """
    feat_img = log_transform(img) if use_log else img
    try:
        thresholds = threshold_multiotsu(feat_img, classes=classes)
    except ValueError:
        # Happens if the image is (near-)constant, e.g. an element with
        # essentially no signal anywhere — nothing meaningful to segment.
        thresholds = np.array([])
        label_img = np.zeros(feat_img.shape, dtype=int)
        return label_img, np.zeros(feat_img.shape, dtype=bool), thresholds
 
    label_img = np.digitize(feat_img, bins=thresholds)
    hot = (classes - 1) if hot_class is None else hot_class
    mask = label_img == hot
    return label_img, mask, thresholds
 
def build_segmented_image(shape, mask):
    """Binary uint8 image from a boolean mask (1 = foreground)."""
    seg = np.zeros(shape, dtype=np.uint8)
    seg[mask] = 1
    return seg

def draw_filtered_labels(labels: np.ndarray, df: pd.DataFrame,
                         label_col: str = 'label') -> np.ndarray:
    """
    Zero out any region in `labels` whose ID is not present in `df`.

    Parameters
    ----------
    labels : np.ndarray
        Integer label image (e.g. from skimage.measure.label).
    df : pd.DataFrame
        DataFrame containing a column of label IDs to keep.
    label_col : str
        Name of the column in `df` that holds label IDs.

    Returns
    -------
    np.ndarray
        Filtered label image; same shape and dtype as `labels`.
    """
    mask = np.isin(labels, df[label_col])
    filtered = np.zeros_like(labels)
    filtered[mask] = labels[mask]
    return filtered

def compute_region_properties(segmented: np.ndarray, intensity: np.ndarray,
                               min_area: int = 1,
                               extra_properties: tuple = ()
                               ) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Label connected components in `segmented` and compute region properties.

    Parameters
    ----------
    segmented : np.ndarray
        Binary image (0 = background, 1 = foreground).
    intensity : np.ndarray
        Intensity image used for mean_intensity measurement.
    min_area : int
        Minimum region area to retain in the output dataframe.
    extra_properties : tuple of str
        Additional skimage regionprops property names to include.

    Returns
    -------
    (label_image, dataframe) : tuple[np.ndarray, pd.DataFrame]
        label_image has the same shape as `segmented`.
        dataframe contains at least: label, area, mean_intensity, centroid-0, centroid-1.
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

def segment_elements_individually_otsu(processed, elements, classes=3,
                                        hot_class=None, use_log=False, min_area=1):
    """
    Multi-Otsu version of segment_elements_individually() — same
    per-element, independent segmentation, but each element's threshold(s)
    come from closed-form histogram analysis instead of iterative KMeans.
 
    Returns
    -------
    label_images : dict {element: 2D int array}
    segmented    : dict {element: 2D uint8 array}  — binary mask of the hot class
    thresholds   : dict {element: 1D array}        — cut points used, per element
    """
    label_images, segmented, thresholds, dataframes = {}, {}, {}, {}
    for el in elements:
        if el not in processed:
            continue
        img = processed[el]
        label_img, mask, th = segment_element_otsu(
            img, classes=classes, hot_class=hot_class, use_log=use_log
        )
        label_images[el] = label_img
        segmented[el] = build_segmented_image(img.shape, mask)
        segmented[el], dataframes[el] = compute_region_properties(segmented[el], img, min_area=min_area, extra_properties=['eccentricity', 'solidity', 'extent'])
        thresholds[el] = th
    return label_images, segmented, thresholds, dataframes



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
