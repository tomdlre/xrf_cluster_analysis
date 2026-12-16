"""Measure properties (element intensity, clusters number, size...) of the different XRF images within ROIs."""
import numpy as np
import pandas as pd
from skimage import measure


def get_region_mapping_pairs(regions, label_mapping):
    """Convert a labelled region image + {label_id: name} dict into (mask, name) pairs."""
    regions_pairs = []
    for mapping in label_mapping:
        img = regions == mapping
        regions_pairs.append((img, label_mapping[mapping]))

    return regions_pairs

def assign_region(df, regions_name_pair, y_col='x', x_col='y',
                  col_name='region', default='extracellular', position_df = None):
    """Assign a region name to each cluster in the dataframe based on its (row, col) position."""
    df_copy = df.copy()
    H, W = regions_name_pair[0][0].shape
    
    rows = np.round(df[y_col].values).clip(0, H - 1).astype(np.int64)
    cols = np.round(df[x_col].values).clip(0, W - 1).astype(np.int64)
    
    assignment = np.full(len(df), default, dtype=object)        
    
    for label_map, name in regions_name_pair:
        # Only assign where not yet assigned (priority: first match wins)
        unassigned = (assignment == default)
        if not unassigned.any():
            break
        raw = np.asarray(label_map)[rows[unassigned], cols[unassigned]]
        matched = raw > 0
        indices = np.where(unassigned)[0][matched]
        assignment[indices] = name

    if position_df is not None:
        df_copy.insert(position_df, col_name, assignment)
    else:
        df_copy[col_name] = assignment
    return df_copy

def measure_region_properties(region_labels, intensity_maps, elements, extra_properties=(), region_type=None):
    """Measure the region properties across multiple intensity maps."""
    base_props = ('label', 'centroid', 'area')
    all_props = base_props + tuple(
        p for p in extra_properties if p not in base_props
    )

    dfs = []
    for el in elements:
        props = measure.regionprops_table(
            region_labels, intensity_maps[el], properties=('mean_intensity',) + all_props 
        )
        df = pd.DataFrame(props)
        if region_type is not None:
            df = df.rename(columns={
                "label": region_type,
                "centroid-0": "x",
                "centroid-1": "y",
                "mean_intensity": f"{el}_avg_intensity"
            })
        else:
            df = df.rename(columns={"centroid-0": "x",
                                    "centroid-1": "y",
                                    "mean_intensity": f"{el}_avg_intensity"})
        dfs.append(df)

    # Merge on label, only pulling in columns not already present
    merged = dfs[0]
    for df in dfs[1:]:
        key = region_type if region_type is not None else "label"
        new_cols = [c for c in df.columns if c not in merged.columns]
        merged = merged.merge(df[[key] + new_cols], on=key, how='outer')
    
    geom_cols = [key, 'x', 'y', 'area']
    other_cols = [c for c in merged.columns if c not in geom_cols]
    merged = merged[geom_cols + other_cols]
    return merged


def measure_cluster_statistics(region_labels, cluster_labels, region_df, intensity_maps, elements):
    """Add per-region, per-element cluster statistics to the region dataframe."""
    label_col = region_df.columns[0]

    rows = []
    for rid in np.unique(region_labels)[0:]:
        rmask = (region_labels == rid)
        row = {label_col: int(rid)}

        for el in elements:
            cl = cluster_labels[el]
            c_in_r = (cl > 0) & rmask

            if c_in_r.any():
                unique_cids = set(np.unique(cl[c_in_r]).tolist())
                n_clusters = len(unique_cids)
                sizes = [int(np.sum((cl == c) & rmask)) for c in unique_cids]
                avg_size = float(np.mean(sizes))
                avg_int = float(np.mean(intensity_maps[el][c_in_r]))
            else:
                n_clusters = 0
                avg_size = np.nan
                avg_int = np.nan

            row[f"{el}_n_clusters"] = n_clusters
            row[f"{el}_avg_cluster_size"] = avg_size
            row[f"{el}_cluster_avg_intensity"] = avg_int

        rows.append(row)

    stats_df = pd.DataFrame(rows)
    return region_df.merge(stats_df, on=label_col, how="left")


def add_column_df(df, column_name, value, position):
    """Just add a column at the designated position."""
    df.insert(position, column_name, value)
    return df

def _prefix_columns(df, prefix, key_col):
    """Rename every column except key_col with a prefix."""
    return df.rename(
        columns={c: f"{prefix}_{c}" for c in df.columns if c != key_col}
    )

def measure_paired_regions(nuclei_labels, membrane_labels, intensity_maps, elements, clusters_labels=None, cluster_elements=None, join='left'):
    """Build one row per nucleus-membrane pair with properties from both images."""
    # --- measure basic region props ---
    nuc_df = measure_region_properties(nuclei_labels, intensity_maps, elements)
    mem_df = measure_region_properties(membrane_labels, intensity_maps, elements)

    # --- add cluster stats if provided (before prefixing so they get prefixed too) ---
    if clusters_labels is not None:
        if cluster_elements is None:
            cluster_elements = elements
        nuc_df = measure_cluster_statistics(
            nuclei_labels, clusters_labels, nuc_df, intensity_maps, cluster_elements
        )
        mem_df = measure_cluster_statistics(
            membrane_labels, clusters_labels, mem_df, intensity_maps, cluster_elements
        )

    key_col = 'label'
    nuc_df = _prefix_columns(nuc_df, prefix='nucleus',  key_col=key_col)
    mem_df = _prefix_columns(mem_df, prefix='membrane', key_col=key_col)

    merged = nuc_df.merge(mem_df, on=key_col, how=join)
    merged = merged.rename(columns={'nucleus_x': 'x', 'nucleus_y': 'y'})
    merged = merged.drop(columns=['membrane_x', 'membrane_y'])

    if join == 'left':
        merged['has_membrane'] = merged['membrane_area'].notna()
    elif join == 'outer':
        merged['has_nucleus']  = merged['nucleus_area'].notna()
        merged['has_membrane'] = merged['membrane_area'].notna()

    return merged