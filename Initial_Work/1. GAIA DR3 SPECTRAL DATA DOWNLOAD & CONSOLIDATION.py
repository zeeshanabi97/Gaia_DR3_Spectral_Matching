
"""
================================================================================
MERGED GAIA DR3 SPECTRAL ANALYSIS PIPELINE
================================================================================
Purpose:
1. Downloads Gaia DR3 asteroid spectral data and taxonomy
2. Computes SNR for quality assessment
3. Generates high-quality spectral plots and analysis
4. Saves all data to ./Data and all results to ./Results

Author: Auto-generated merged pipeline
Date: 2025-12-28
================================================================================
"""

from astroquery.vizier import Vizier
from astroquery.gaia import Gaia
from astropy.table import vstack, Table
import pandas as pd
import numpy as np
import pickle
import os
import time
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"
TABLES_DIR = RESULTS_DIR / "Tables"

for directory in [DATA_DIR, RESULTS_DIR, PLOTS_DIR, TABLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MAGNITUDE_LIMIT = 15
BATCH_SIZE = 100
HIGH_SNR_THRESHOLD = 1200
LOW_SNR_CUTOFF = 150

GAIA_WAVELENGTHS_UM = np.array([
    0.374, 0.418, 0.462, 0.506, 0.550, 0.594, 0.638, 0.682,
    0.726, 0.770, 0.814, 0.858, 0.902, 0.946, 0.990, 1.034
])

GAIA_WAVELENGTHS_NM = GAIA_WAVELENGTHS_UM * 1000

print("="*80)
print("GAIA DR3 SPECTRAL ANALYSIS PIPELINE")
print("="*80)
print(f"Data directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"Magnitude limit: G ≤ {MAGNITUDE_LIMIT}")
print()

# ============================================================================
# PART 1: DATA DOWNLOAD & CONSOLIDATION
# ============================================================================
print("\nPART 1: DATA DOWNLOAD & CONSOLIDATION")
print("="*80)

print("\nSTEP 1.1: Downloading Mahlke 2022 taxonomy from VizieR...")
print("-" * 80)
try:
    v = Vizier(columns=['**'], row_limit=-1)
    catalog_list = v.get_catalogs('J/A+A/665/A26')
    taxonomy_table = catalog_list[0]
    print(f"✓ Downloaded {len(taxonomy_table)} asteroid classifications")
except Exception as e:
    print(f"✗ Error downloading from VizieR: {e}")
    raise

print("\nSTEP 1.2: Extracting asteroid numbers...")
print("-" * 80)
asteroid_numbers = [num for num in taxonomy_table['Number'].data.tolist() if num is not None]
print(f"✓ Valid asteroid numbers: {len(asteroid_numbers)}")

print("\nSTEP 1.3: Querying Gaia DR3 for metadata...")
print("-" * 80)

def query_gaia_metadata_batch(numbers_batch, max_magnitude=15):
    numbers_str = ','.join(map(str, numbers_batch))
    query = f"""
    SELECT s.source_id, s.number_mp, s.denomination,
           s.num_of_spectra, s.nb_samples,
           AVG(o.g_mag) as mean_g_mag,
           MIN(o.g_mag) as min_g_mag,
           MAX(o.g_mag) as max_g_mag,
           COUNT(DISTINCT o.epoch) as num_epochs
    FROM gaiadr3.sso_reflectance_spectrum s
    JOIN gaiadr3.sso_observation o ON s.source_id = o.source_id
    WHERE s.number_mp IN ({numbers_str})
      AND s.nb_samples >= 16
    GROUP BY s.source_id, s.number_mp, s.denomination, s.num_of_spectra, s.nb_samples
    HAVING MAX(o.g_mag) <= {max_magnitude}
    """
    job = Gaia.launch_job(query)
    return job.get_results()

all_metadata = []
total_batches = (len(asteroid_numbers) - 1) // BATCH_SIZE + 1
print(f"Processing {total_batches} batches...")

for i in range(0, len(asteroid_numbers), BATCH_SIZE):
    batch = asteroid_numbers[i:i+BATCH_SIZE]
    batch_num = i // BATCH_SIZE + 1
    print(f" Batch {batch_num}/{total_batches} ({len(batch)} asteroids)...", end=" ")
    try:
        results = query_gaia_metadata_batch(batch, max_magnitude=MAGNITUDE_LIMIT)
        if len(results) > 0:
            all_metadata.append(results)
            print(f"✓ Found {len(results)} spectra")
        else:
            print("(No spectra)")
    except Exception as e:
        print(f"✗ Error: {e}")
        continue
    time.sleep(0.3)

print()

print("STEP 1.4: Merging metadata with taxonomy...")
print("-" * 80)
if len(all_metadata) == 0:
    raise ValueError("No Gaia spectra found matching criteria.")

combined_metadata = vstack(all_metadata)
print(f"✓ Total Gaia spectra found: {len(combined_metadata)}")

taxonomy_df = pd.DataFrame({
    'Number': taxonomy_table['Number'].data,
    'class': taxonomy_table['class'].data
})

metadata_df = combined_metadata.to_pandas()
final_metadata = metadata_df.merge(taxonomy_df, left_on='number_mp', right_on='Number', how='left')
print(f"✓ Merged dataset: {len(final_metadata)} asteroids")

metadata_csv = DATA_DIR / 'gaia_dr3_metadata.csv'
final_metadata.to_csv(metadata_csv, index=False)
print(f"✓ Metadata saved: {metadata_csv}")

print("\nSTEP 1.5: Downloading spectral data...")
print("-" * 80)
source_ids = final_metadata['source_id'].unique()
print(f"Processing {len(source_ids)} unique sources...")

def download_spectra_batch(source_ids_batch):
    source_ids_str = ','.join(map(str, source_ids_batch))
    query = f"""
    SELECT source_id, number_mp, denomination,
           reflectance_spectrum, reflectance_spectrum_err,
           num_of_spectra, nb_samples
    FROM gaiadr3.sso_reflectance_spectrum
    WHERE source_id IN ({source_ids_str})
    """
    try:
        job = Gaia.launch_job(query)
        return job.get_results()
    except Exception as e:
        print(f" Error: {e}")
        return None

all_spectra = []
total_batches_spectra = (len(source_ids) - 1) // BATCH_SIZE + 1

for i in range(0, len(source_ids), BATCH_SIZE):
    batch = source_ids[i:i+BATCH_SIZE]
    batch_num = i // BATCH_SIZE + 1
    print(f" Batch {batch_num}/{total_batches_spectra} ({len(batch)} sources)...", end=" ")
    results = download_spectra_batch(batch)
    if results is not None and len(results) > 0:
        all_spectra.append(results)
        print(f"✓ Downloaded {len(results)} spectra")
    else:
        print("(No data)")
    time.sleep(0.3)

print()

print("STEP 1.6: Saving spectral data...")
print("-" * 80)
if len(all_spectra) == 0:
    print("⚠ Warning: No spectral data retrieved")
    combined_spectra = None
else:
    combined_spectra = vstack(all_spectra)
    print(f"✓ Total spectra: {len(combined_spectra)}")

    pkl_path = DATA_DIR / 'all_types_spectra.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(combined_spectra, f)
    print(f"✓ PKL saved: {pkl_path}")

# ============================================================================
# PART 2: SNR ANALYSIS
# ============================================================================
print("\n\nPART 2: SNR ANALYSIS")
print("="*80)

if combined_spectra is None or len(combined_spectra) == 0:
    print("⚠ Skipping SNR analysis - no spectral data available")
    snr_results = {}
    snr_df = pd.DataFrame()
else:
    print("\nSTEP 2.1: Preparing spectra...")
    print("-" * 80)

    spectra_dict = {}
    errors_dict = {}

    for row in combined_spectra:
        src_id = row['source_id']
        refl = row['reflectance_spectrum']

        if np.ma.is_masked(refl):
            refl = refl.filled(np.nan)

        refl_err = row['reflectance_spectrum_err'] if 'reflectance_spectrum_err' in row.colnames else None
        if refl_err is not None and np.ma.is_masked(refl_err):
            refl_err = refl_err.filled(np.nan)

        spectra_dict[src_id] = refl
        if refl_err is not None:
            errors_dict[src_id] = refl_err

    print(f"✓ Prepared {len(spectra_dict)} spectra")

    print("\nSTEP 2.2: Computing SNR...")
    print("-" * 80)

    def compute_snr(flux, flux_err=None):
        flux = np.array(flux)
        valid_mask = ~np.isnan(flux)
        if np.sum(valid_mask) == 0:
            return 0.0
        flux = flux[valid_mask]

        if flux_err is not None:
            flux_err = np.array(flux_err)
            flux_err = flux_err[valid_mask]
            valid_err = flux_err > 0
            if np.sum(valid_err) > 0:
                snr = np.mean(flux[valid_err] / flux_err[valid_err])
            else:
                snr = 0.0
        else:
            std_val = np.std(flux)
            if std_val > 0:
                snr = np.mean(flux) / std_val
            else:
                snr = 0.0
        return snr

    snr_results = {}
    for src_id, refl in spectra_dict.items():
        err = errors_dict.get(src_id, None)
        snr_results[src_id] = compute_snr(refl, err)

    snr_values = np.array(list(snr_results.values()))
    valid_snr = snr_values[snr_values > 0]

    if len(valid_snr) > 0:
        print(f"Mean SNR: {np.mean(valid_snr):.2f}")
        print(f"Median SNR: {np.median(valid_snr):.2f}")
        print(f"Min SNR: {np.min(valid_snr):.2f}")
        print(f"Max SNR: {np.max(valid_snr):.2f}")

    print("\nSTEP 2.3: Saving SNR results...")
    print("-" * 80)

    snr_df = pd.DataFrame({
        'source_id': list(snr_results.keys()),
        'SNR': list(snr_results.values())
    })
    snr_df['Flag'] = snr_df['SNR'].apply(
        lambda x: 'High' if x > HIGH_SNR_THRESHOLD else ('Low' if x < LOW_SNR_CUTOFF else 'Medium')
    )

    snr_csv = TABLES_DIR / 'snr_analysis.csv'
    snr_df.to_csv(snr_csv, index=False)
    print(f"✓ SNR results saved: {snr_csv}")

    print("\nSTEP 2.4: Plotting SNR distribution...")
    print("-" * 80)

    plt.figure(figsize=(10, 6))
    plt.hist(valid_snr, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(HIGH_SNR_THRESHOLD, color='red', linestyle='--', linewidth=2, 
                label=f'High SNR Threshold = {HIGH_SNR_THRESHOLD}')
    plt.axvline(LOW_SNR_CUTOFF, color='orange', linestyle='--', linewidth=2,
                label=f'Low SNR Cutoff = {LOW_SNR_CUTOFF}')
    plt.xlabel('SNR', fontsize=12)
    plt.ylabel('Number of Asteroids', fontsize=12)
    plt.title('Gaia DR3 Asteroid SNR Distribution', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    snr_plot = PLOTS_DIR / 'snr_distribution.png'
    plt.savefig(snr_plot, dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'snr_distribution.pdf', bbox_inches='tight')
    print(f"✓ SNR plot saved: {snr_plot}")
    plt.close()

# ============================================================================
# PART 3: SPECTRAL PLOTTING & ANALYSIS
# ============================================================================
print("\n\nPART 3: SPECTRAL PLOTTING & ANALYSIS")
print("="*80)

if combined_spectra is None or len(combined_spectra) == 0:
    print("⚠ Skipping spectral analysis - no data available")
else:
    print("\nSTEP 3.1: Preparing data for plotting...")
    print("-" * 80)

    df = combined_spectra.to_pandas()
    print(f"✓ Total measurements: {len(df)}")
    print(f"✓ Unique asteroids: {df['source_id'].nunique()}")

    def get_asteroid_spectrum(source_id):
        row = df[df['source_id'] == source_id].iloc[0]
        refl = row['reflectance_spectrum']
        refl_err = row['reflectance_spectrum_err'] if 'reflectance_spectrum_err' in df.columns else np.zeros_like(refl)

        if isinstance(refl, str):
            refl = np.fromstring(refl.replace('[','').replace(']','').replace('\n',''), sep=' ')
        if isinstance(refl_err, str):
            refl_err = np.fromstring(refl_err.replace('[','').replace(']','').replace('\n',''), sep=' ')

        return {
            'source_id': source_id,
            'number_mp': row['number_mp'],
            'denomination': row['denomination'],
            'wavelengths': GAIA_WAVELENGTHS_NM,
            'reflectance': np.array(refl, dtype=float),
            'reflectance_err': np.array(refl_err, dtype=float),
            'num_of_spectra': row['num_of_spectra']
        }

    print("\nSTEP 3.2: Plotting sample spectra...")
    print("-" * 80)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    unique_asteroids = df['source_id'].unique()[:6]

    for idx, source_id in enumerate(unique_asteroids):
        if idx >= 6:
            break
        spectrum = get_asteroid_spectrum(source_id)
        ax = axes[idx]

        ax.errorbar(spectrum['wavelengths'], spectrum['reflectance'],
                   yerr=spectrum['reflectance_err'],
                   marker='o', linestyle='-', capsize=4, markersize=6,
                   linewidth=2, elinewidth=1.5)

        title = f"{spectrum['denomination']}\nID: {spectrum['source_id']}"
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Wavelength (nm)', fontsize=10)
        ax.set_ylabel('Reflectance', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(350, 1150)

        print(f"Asteroid {idx+1}: {spectrum['denomination']} (ID: {spectrum['source_id']})")

    plt.tight_layout()
    sample_plot = PLOTS_DIR / 'sample_spectra.png'
    plt.savefig(sample_plot, dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'sample_spectra.pdf', bbox_inches='tight')
    print(f"\n✓ Sample spectra plot saved: {sample_plot}")
    plt.close()

    print("\nSTEP 3.3: Spectral slope analysis...")
    print("-" * 80)

    slopes = []
    count = 0
    for source_id in df['source_id'].unique():
        if count >= 50:
            break
        spectrum = get_asteroid_spectrum(source_id)
        wl = spectrum['wavelengths']
        refl = spectrum['reflectance']

        if len(wl) > 5 and not np.any(np.isnan(refl)):
            coeffs = np.polyfit(wl, refl, 1)
            slope = coeffs[0]
            slopes.append(slope)
            count += 1
            if count <= 10:
                print(f"{str(spectrum['denomination']):15s} - Slope: {slope:+.6f} per nm")

    if slopes:
        print(f"\nMean spectral slope: {np.mean(slopes):+.6f} per nm")
        print(f"Std spectral slope: {np.std(slopes):.6f} per nm")

    print("\nSTEP 3.4: Creating summary table...")
    print("-" * 80)

    summary_data = []
    all_ids = df['source_id'].unique()

    for i, source_id in enumerate(all_ids):
        if (i+1) % 500 == 0:
            print(f" Processed {i+1}...")
        spectrum = get_asteroid_spectrum(source_id)
        if len(spectrum['reflectance']) > 0:
            summary_data.append({
                'source_id': spectrum['source_id'],
                'number_mp': spectrum['number_mp'],
                'denomination': spectrum['denomination'],
                'num_spectrum_points': len(spectrum['reflectance']),
                'num_observations': spectrum['num_of_spectra'],
                'mean_reflectance': np.mean(spectrum['reflectance']),
                'max_reflectance': np.max(spectrum['reflectance']),
                'min_reflectance': np.min(spectrum['reflectance'])
            })

    summary_df = pd.DataFrame(summary_data)
    summary_csv = TABLES_DIR / 'spectra_summary.csv'
    summary_df.to_csv(summary_csv, index=False)
    print(f"\n✓ Summary saved: {summary_csv}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PIPELINE COMPLETE - SUMMARY")
print("="*80)
print(f"\nData directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"\nFiles created:")
print(f" Data:")
print(f"  - gaia_dr3_metadata.csv")
print(f"  - all_types_spectra.pkl")
print(f" Results/Tables:")
print(f"  - snr_analysis.csv")
print(f"  - spectra_summary.csv")
print(f" Results/Plots:")
print(f"  - snr_distribution.png/pdf")
print(f"  - sample_spectra.png/pdf")
print("\n" + "="*80)
