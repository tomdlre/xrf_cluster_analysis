import os
import numpy as np
import pandas as pd
import sys
sys.path.append('../src') 
from xrf_sample_class import XRFSample


class XRFExperiment:
    """
    Top-level container for an XRF imaging experiment.

    Manages a collection of XRFSample objects, handles folder discovery,
    batch processing, group assignment, and aggregated analysis outputs.

    Attributes
    ----------
    samples : dict[str, XRFSample]
        All loaded samples, keyed by sample name.
    element_keys : list[str]
        Filename substrings used to identify element channels
        (e.g. ['wCa_', 'wCu_', 'wFe_', 'wZn_']).
    groups : dict[str, str]
        Maps sample name -> group label (e.g. 'control', 'condition 1').
        Populated via assign_groups().
    results_df : pd.DataFrame | None
        Concatenated flat results across all samples. Populated after combine_all().
    means_df : pd.DataFrame | None
        Per-sample per-element per-location means. Populated after aggregate().
    densities_df : pd.DataFrame | None
        Tissue-normalised cluster densities and intensities. Populated after aggregate().
    """

    def __init__(self, element_keys: list[str]):
        """
        Parameters
        ----------
        element_keys : list[str]
            Filename substrings identifying element channels
            (e.g. ['wCa_', 'wCu_', 'wFe_', 'wZn_']).
            Do not include 'wP_' or 'wCl_' — these are handled automatically.
        """
        self.element_keys = element_keys
        self.samples: dict[str, XRFSample] = {}
        self.groups: dict[str, str] = {}

        self.results_df: pd.DataFrame | None = None
        self.means_df: pd.DataFrame | None = None
        self.densities_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def from_root(cls, root: str, element_keys: list[str]) -> "XRFExperiment":
        """
        Instantiate an XRFExperiment by walking a root directory.
        Each immediate subdirectory is treated as one sample folder.

        Parameters
        ----------
        root : str
            Root directory containing one subfolder per sample.
        element_keys : list[str]
            Filename substrings identifying element channels.

        Returns
        -------
        XRFExperiment (samples loaded but not yet processed)
        """
        experiment = cls(element_keys)

        for entry in sorted(os.scandir(root), key=lambda e: e.name):
            if entry.is_dir():
                sample = XRFSample.from_folder(entry.path, element_keys)
                experiment.samples[sample.name] = sample
                print(f"Loaded: {sample.name}  ({len(sample.elements)} elements)")

        return experiment

    def add_sample(self, sample: XRFSample) -> None:
        """Manually register a pre-built XRFSample."""
        self.samples[sample.name] = sample

    # ------------------------------------------------------------------
    # Group assignment
    # ------------------------------------------------------------------

    def assign_groups(self, group_map: dict[str, list[str]]) -> "XRFExperiment":
        """
        Assign each sample to a named experimental group.

        Parameters
        ----------
        group_map : dict[str, list[str]]
            Maps group label -> list of sample names.
            e.g. {'control': ['234_22', '234_24'],
                  'condition 1': ['157_35', '157_36']}

        Returns
        -------
        self
        """
        self.groups = {}
        for group_label, sample_names in group_map.items():
            for name in sample_names:
                self.groups[name] = group_label

        unassigned = [n for n in self.samples if n not in self.groups]
        if unassigned:
            print(f"Warning: {len(unassigned)} sample(s) not assigned to any group: {unassigned}")

        return self

    def get_group(self, sample_name: str) -> str:
        """Return the group label for a sample, or 'unknown' if unassigned."""
        return self.groups.get(sample_name, 'unknown')

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_all(self, **kwargs) -> "XRFExperiment":
        """
        Call .process() on every sample.
        All keyword arguments are forwarded to XRFSample.process().

        Returns
        -------
        self
        """
        for name, sample in self.samples.items():
            print(f"Processing: {name} ...")
            try:
                sample.process(**kwargs)
            except Exception as e:
                print(f"  ERROR in '{name}': {e}")
        return self

    def combine_all(self) -> "XRFExperiment":
        """
        Call .combine() on every processed sample and concatenate results.

        Returns
        -------
        self
        """
        all_dfs = []
        for name, sample in self.samples.items():
            if not sample.is_processed:
                print(f"Skipping '{name}': not yet processed.")
                continue
            try:
                sample.combine()
                df = sample.results_df.copy()
                df['lung_group'] = self.get_group(name)
                all_dfs.append(df)
            except Exception as e:
                print(f"  ERROR combining '{name}': {e}")

        if all_dfs:
            self.results_df = pd.concat(all_dfs, ignore_index=True)

        return self

    def run(self, **process_kwargs) -> "XRFExperiment":
        """
        Convenience method: process_all -> combine_all -> aggregate.
        Keyword arguments are forwarded to process_all.

        Returns
        -------
        self
        """
        return self.process_all(**process_kwargs).combine_all().aggregate()

    # ------------------------------------------------------------------
    # Aggregation and analysis
    # ------------------------------------------------------------------

    def aggregate(self, pixel_size_um: float = 0.2,
                  exclude_elements: list[str] | None = None) -> "XRFExperiment":
        """
        Compute per-sample means and tissue-normalised densities.
        Populates self.means_df and self.densities_df.

        Parameters
        ----------
        pixel_size_um : float
            Physical size of one pixel in micrometres (used for area conversion).
        exclude_elements : list[str] | None
            Elements to exclude from the filtered means (e.g. ['S']).

        Returns
        -------
        self
        """
        if self.results_df is None:
            raise RuntimeError("Call combine_all() before aggregate().")

        exclude = set(exclude_elements or [])
        pixel_area = pixel_size_um ** 2

        # --- means per sample / element / location / group ---
        means = self.results_df.groupby(
            ['samples', 'element', 'location', 'lung_group'], as_index=False
        ).mean(numeric_only=True)

        sizes = self.results_df.groupby(
            ['samples', 'element', 'location', 'lung_group'], as_index=False
        ).size()

        means['cluster_number'] = sizes['size']
        means_filtered = means[~means['element'].isin(exclude)].copy()
        means_filtered['cluster_size_um'] = means_filtered['cluster_size'] * pixel_area
        self.means_df = means_filtered

        # --- tissue-normalised densities per sample / element ---
        records = []
        for sample_name in means['samples'].unique():
            sample_obj = self.samples.get(sample_name)
            if sample_obj is None:
                continue

            for element_name in means['element'].unique():
                tissue_area_px = means[
                    (means['samples'] == sample_name)
                ]['tissue_area'].mean()
                tissue_area_um = tissue_area_px * pixel_area

                tot_clusters = means[
                    (means['samples'] == sample_name) &
                    (means['element'] == element_name)
                ]['cluster_number'].sum()

                tissue_intensity = self._get_background_intensity(
                    sample_name, element_name
                )

                nuclei_count = self._get_location_count(
                    means, sample_name, element_name, 'nuclei'
                )
                membrane_count = self._get_location_count(
                    means, sample_name, element_name, 'membrane'
                )

                records.append({
                    'samples': sample_name,
                    'element': element_name,
                    'lung_group': self.get_group(sample_name),
                    'tissue_area_um': tissue_area_um,
                    'tissue_average_intensity': tissue_intensity,
                    'total_clusters': tot_clusters,
                    'density_cluster': tot_clusters / tissue_area_um if tissue_area_um else np.nan,
                    'density_cluster_nuclei': nuclei_count,
                    'density_cluster_membrane': membrane_count,
                    'density_intensity': tissue_intensity / tissue_area_um if tissue_area_um else np.nan,
                })

        self.densities_df = pd.DataFrame(records)
        return self

    # ------------------------------------------------------------------
    # Aggregation helpers
    # ------------------------------------------------------------------

    def _get_background_intensity(self, sample_name: str,
                                  element_name: str) -> float:
        """Retrieve the tissue mean intensity from the background region."""
        if self.results_df is None:
            return np.nan
        mask = (
            (self.results_df['samples'] == sample_name) &
            (self.results_df['element'] == element_name) &
            (self.results_df['location'] == 'non_cellular')
        )
        vals = self.results_df.loc[mask, 'cluster_intensity']
        return float(vals.mean()) if not vals.empty else np.nan

    @staticmethod
    def _get_location_count(means: pd.DataFrame, sample_name: str,
                            element_name: str, location: str) -> int:
        """Return cluster count for a given sample / element / location."""
        row = means[
            (means['samples'] == sample_name) &
            (means['element'] == element_name) &
            (means['location'] == location)
        ]
        return int(row['cluster_number'].values[0]) if not row.empty else 0

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_results(self, output_dir: str) -> None:
        """
        Save all result dataframes to CSV files in output_dir.

        Files written:
          - results.csv       (flat per-cluster results)
          - means.csv         (per-sample per-element means)
          - densities.csv     (tissue-normalised densities)
        """
        os.makedirs(output_dir, exist_ok=True)
        for fname, df in [
            ('results.csv', self.results_df),
            ('means.csv', self.means_df),
            ('densities.csv', self.densities_df),
        ]:
            if df is not None:
                path = os.path.join(output_dir, fname)
                df.to_csv(path, index=False)
                print(f"Saved: {path}")
            else:
                print(f"Skipped (not computed): {fname}")

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def get_sample(self, name: str) -> XRFSample:
        if name not in self.samples:
            raise KeyError(f"Sample '{name}' not found. Available: {self.sample_names}")
        return self.samples[name]

    @property
    def sample_names(self) -> list[str]:
        return list(self.samples.keys())

    def __len__(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:
        return (f"XRFExperiment("
                f"{len(self.samples)} samples, "
                f"elements={self.element_keys}, "
                f"groups={list(set(self.groups.values()))})")