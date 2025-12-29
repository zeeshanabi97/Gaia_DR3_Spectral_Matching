
"""
================================================================================
SPECTRAL CORRECTION & VALIDATION PIPELINE
================================================================================
Purpose:
1. Applies Tinaut-Ruano et al. (2023) blue wavelength corrections to Gaia spectra
2. Compares corrected Gaia spectra with ECAS photometry
3. Computes error covariance and correlation matrices
4. Saves processed data to ./Data and all results to ./Results
5. Creates comprehensive appendix plots for ALL asteroids

Author: Auto-generated merged pipeline
Date: 2025-12-28
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.table import Table, Column
import pickle
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"
TABLES_DIR = RESULTS_DIR / "Tables"
APPENDIX_DIR = RESULTS_DIR / "Appendix_Plots"

for directory in [DATA_DIR, RESULTS_DIR, PLOTS_DIR, TABLES_DIR, APPENDIX_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Tinaut-Ruano et al. (2023) correction factors
CORRECTION_FACTORS = {
    0.374: 1.07,
    0.418: 1.05,
    0.462: 1.02,
    0.506: 1.01,
    0.550: 1.00
}

GAIA_WAVELENGTHS_UM = np.array([
    0.374, 0.418, 0.462, 0.506, 0.550, 0.594, 0.638, 0.682,
    0.726, 0.770, 0.814, 0.858, 0.902, 0.946, 0.990, 1.034
])

GAIA_WAVELENGTHS_NM = GAIA_WAVELENGTHS_UM * 1000

ECAS_WAVELENGTHS = np.array([0.34, 0.44, 0.55, 0.70, 0.85, 0.94, 1.04])

print("="*80)
print("SPECTRAL CORRECTION & VALIDATION PIPELINE")
print("="*80)
print(f"Data directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"Appendix plots directory: {APPENDIX_DIR}")
print()

# ============================================================================
# PART 1: BLUE WAVELENGTH CORRECTION
# ============================================================================
print("\nPART 1: BLUE WAVELENGTH CORRECTION")
print("="*80)

def apply_correction(reflectance_spectrum, wavelengths=GAIA_WAVELENGTHS_UM):
    """Apply Tinaut-Ruano multiplicative correction factors."""
    reflectance = np.atleast_1d(np.array(reflectance_spectrum, dtype=float))
    corrected = reflectance.copy()
    for i, wl in enumerate(wavelengths):
        if wl in CORRECTION_FACTORS:
            corrected[i] *= CORRECTION_FACTORS[wl]
    return corrected

def compute_spectral_slope(wavelengths, reflectances, wl_min=0.4, wl_max=0.55):
    """Compute linear spectral slope (μm^-1) in a given range."""
    mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
    if np.sum(mask) < 2:
        return np.nan
    coeffs = np.polyfit(wavelengths[mask], reflectances[mask], 1)
    return coeffs[0]

def analyze_correction_effect(original_spectrum, wavelengths=GAIA_WAVELENGTHS_UM):
    """Compute slopes before and after correction."""
    corrected_spectrum = apply_correction(original_spectrum, wavelengths)
    slope_blue_orig = compute_spectral_slope(wavelengths, original_spectrum, 0.4, 0.55)
    slope_blue_corr = compute_spectral_slope(wavelengths, corrected_spectrum, 0.4, 0.55)
    return {
        'corrected_spectrum': corrected_spectrum,
        'slope_blue_original': slope_blue_orig,
        'slope_blue_corrected': slope_blue_corr,
        'slope_change_blue': slope_blue_corr - slope_blue_orig
    }

print("\nSTEP 1.1: Loading raw spectra...")
print("-" * 80)

input_pkl_path = DATA_DIR / 'all_types_spectra.pkl'
if not input_pkl_path.exists():
    print(f"ERROR: Input file not found: {input_pkl_path}")
    print("Please run the main Gaia download pipeline first.")
    raise FileNotFoundError(str(input_pkl_path))

with open(input_pkl_path, 'rb') as f:
    raw_table = pickle.load(f)

print(f"✓ Loaded {len(raw_table)} spectra")

print("\nSTEP 1.2: Detecting data format and reconstructing spectra...")
print("-" * 80)

first_element = raw_table['reflectance_spectrum'][0]
is_scalar = np.isscalar(first_element) or (isinstance(first_element, np.ndarray) and first_element.ndim == 0)

reconstructed_rows = []

if is_scalar:
    print("Detected: Long format - grouping by source_id...")
    df = raw_table.to_pandas()
    grouped = df.groupby('source_id')

    for src_id, group in grouped:
        if len(group) == 16:
            refl = group['reflectance_spectrum'].values
            refl_err = group['reflectance_spectrum_err'].values if 'reflectance_spectrum_err' in group.columns else None
            meta = group.iloc[0]

            reconstructed_rows.append({
                'source_id': src_id,
                'number_mp': meta['number_mp'],
                'denomination': meta['denomination'],
                'num_of_spectra': meta['num_of_spectra'],
                'nb_samples': meta['nb_samples'],
                'reflectance_spectrum': refl,
                'reflectance_spectrum_err': refl_err
            })
else:
    print("Detected: Array format - using direct extraction...")
    for row in raw_table:
        reconstructed_rows.append({
            'source_id': row['source_id'],
            'number_mp': row['number_mp'],
            'denomination': row['denomination'],
            'num_of_spectra': row['num_of_spectra'],
            'nb_samples': row['nb_samples'],
            'reflectance_spectrum': row['reflectance_spectrum'],
            'reflectance_spectrum_err': row['reflectance_spectrum_err'] if 'reflectance_spectrum_err' in row.colnames else None
        })

print(f"✓ Prepared {len(reconstructed_rows)} full spectra")

print("\nSTEP 1.3: Applying Tinaut-Ruano corrections...")
print("-" * 80)

corrected_spectra = []
slope_blue_original = []
slope_blue_corrected = []
slope_change_blue = []

for i, row in enumerate(reconstructed_rows):
    original_spectrum = row['reflectance_spectrum']
    analysis = analyze_correction_effect(original_spectrum)

    corrected_spectra.append(analysis['corrected_spectrum'])
    slope_blue_original.append(analysis['slope_blue_original'])
    slope_blue_corrected.append(analysis['slope_blue_corrected'])
    slope_change_blue.append(analysis['slope_change_blue'])

    if (i + 1) % 100 == 0:
        print(f" Processed {i + 1}/{len(reconstructed_rows)} asteroids...")

print(f"✓ Applied corrections to all {len(reconstructed_rows)} spectra")

print("\nSTEP 1.4: Creating corrected data table...")
print("-" * 80)

corrected_table = Table()
corrected_table['source_id'] = [row['source_id'] for row in reconstructed_rows]
corrected_table['number_mp'] = [row['number_mp'] for row in reconstructed_rows]
corrected_table['denomination'] = [row['denomination'] for row in reconstructed_rows]
corrected_table['num_of_spectra'] = [row['num_of_spectra'] for row in reconstructed_rows]
corrected_table['nb_samples'] = [row['nb_samples'] for row in reconstructed_rows]

corrected_table['reflectance_spectrum'] = Column(
    data=[row['reflectance_spectrum'] for row in reconstructed_rows],
    dtype='f8',
    shape=(len(GAIA_WAVELENGTHS_UM),),
    description='Original reflectance spectrum'
)

# Handle errors safely
try:
    corrected_table['reflectance_spectrum_err'] = Column(
        data=[row['reflectance_spectrum_err'] for row in reconstructed_rows],
        dtype='f8',
        shape=(len(GAIA_WAVELENGTHS_UM),)
    )
except:
    corrected_table['reflectance_spectrum_err'] = np.zeros((len(reconstructed_rows), len(GAIA_WAVELENGTHS_UM)))

corrected_table['corrected_spectrum'] = Column(
    data=corrected_spectra,
    dtype='f8',
    shape=(len(GAIA_WAVELENGTHS_UM),),
    description='Tinaut-Ruano corrected spectrum'
)

corrected_table['slope_blue_original'] = slope_blue_original
corrected_table['slope_blue_corrected'] = slope_blue_corrected
corrected_table['slope_change_blue'] = slope_change_blue

print(f"✓ Created table with {len(corrected_table)} rows and {len(corrected_table.colnames)} columns")

print("\nSTEP 1.5: Saving corrected spectra...")
print("-" * 80)

pkl_output = DATA_DIR / 'all_types_corrected.pkl'
with open(pkl_output, 'wb') as f:
    pickle.dump(corrected_table, f)
print(f"✓ Saved: {pkl_output}")

try:
    fits_output = DATA_DIR / 'all_types_corrected.fits'
    corrected_table.write(str(fits_output), format='fits', overwrite=True)
    print(f"✓ Saved: {fits_output}")
except Exception as e:
    print(f"⚠ Could not save FITS: {e}")

print("\nSTEP 1.6: Plotting correction summary...")
print("-" * 80)

n_plots = min(20, len(corrected_table))
n_cols = 4
n_rows = (n_plots + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
axes = axes.flatten() if n_plots > 1 else [axes]

for idx in range(n_plots):
    ax = axes[idx]
    row = corrected_table[idx]

    ax.plot(GAIA_WAVELENGTHS_UM, row['reflectance_spectrum'], 'o-', 
            color='red', alpha=0.7, label='Original' if idx == 0 else '')
    ax.plot(GAIA_WAVELENGTHS_UM, row['corrected_spectrum'], 's-', 
            color='black', label='Corrected' if idx == 0 else '')
    ax.axvspan(0.35, 0.55, alpha=0.05, color='blue')
    ax.set_xlim(0.35, 1.05)
    ax.set_xlabel('Wavelength [μm]', fontsize=8)
    ax.set_ylabel('Reflectance', fontsize=8)
    ax.set_title(row['denomination'], fontsize=9)
    ax.grid(True, alpha=0.3)

for idx in range(n_plots, len(axes)):
    axes[idx].set_visible(False)

if n_plots > 0:
    axes[0].legend(fontsize=8)

plt.tight_layout()
plt.suptitle('Blue Wavelength Correction: Original vs Corrected', fontsize=14, y=1.00)

correction_plot = PLOTS_DIR / 'blue_correction_summary.png'
plt.savefig(correction_plot, dpi=300, bbox_inches='tight')
plt.savefig(PLOTS_DIR / 'blue_correction_summary.pdf', bbox_inches='tight')
print(f"✓ Saved: {correction_plot}")
plt.close()

# Statistics
valid_slopes = ~np.isnan(slope_change_blue)
if np.any(valid_slopes):
    print(f"\nCorrection statistics:")
    print(f"  Mean slope change: {np.mean(np.array(slope_change_blue)[valid_slopes]):.4f} μm⁻¹")
    print(f"  Median slope change: {np.median(np.array(slope_change_blue)[valid_slopes]):.4f} μm⁻¹")

# ============================================================================
# PART 1B: COMPREHENSIVE APPENDIX PLOTS (ALL ASTEROIDS)
# ============================================================================
print("\nSTEP 1.7: Creating comprehensive appendix plots for ALL asteroids...")
print("-" * 80)

total_asteroids = len(corrected_table)
asteroids_per_page = 30  # 6 columns × 5 rows per page
total_pages = (total_asteroids + asteroids_per_page - 1) // asteroids_per_page

print(f"Generating {total_pages} appendix pages for {total_asteroids} asteroids...")
print(f"Layout: 6 columns × 5 rows = {asteroids_per_page} asteroids per page")

for page_num in range(total_pages):
    start_idx = page_num * asteroids_per_page
    end_idx = min(start_idx + asteroids_per_page, total_asteroids)
    n_on_page = end_idx - start_idx

    print(f"  Page {page_num + 1}/{total_pages}: asteroids {start_idx + 1}-{end_idx}...")

    # Create 6x5 grid
    fig, axes = plt.subplots(5, 6, figsize=(20, 14))
    axes = axes.flatten()

    for i, idx in enumerate(range(start_idx, end_idx)):
        ax = axes[i]
        row = corrected_table[idx]

        # Plot original and corrected
        ax.plot(GAIA_WAVELENGTHS_UM, row['reflectance_spectrum'], 'o-', 
                color='#E74C3C', alpha=0.7, markersize=4, linewidth=1.5,
                label='Original' if i == 0 else '')
        ax.plot(GAIA_WAVELENGTHS_UM, row['corrected_spectrum'], 's-', 
                color='#2C3E50', markersize=4, linewidth=1.5,
                label='Corrected' if i == 0 else '')

        # Highlight blue region
        ax.axvspan(0.35, 0.55, alpha=0.08, color='blue')

        ax.set_xlim(0.35, 1.05)
        ax.set_xlabel('λ [μm]', fontsize=7)
        ax.set_ylabel('Reflectance', fontsize=7)
        ax.set_title(f"{row['denomination']}", fontsize=8, fontweight='bold')
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
        ax.tick_params(labelsize=6)

    # Hide unused subplots
    for i in range(n_on_page, len(axes)):
        axes[i].set_visible(False)

    # Add legend on first plot
    if n_on_page > 0:
        axes[0].legend(fontsize=7, loc='upper right', framealpha=0.9)

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.suptitle(f'Blue Wavelength Correction — Appendix Page {page_num + 1}/{total_pages}', 
                 fontsize=16, fontweight='bold', y=0.995)

    # Save page
    page_file = APPENDIX_DIR / f'appendix_correction_page_{page_num + 1:03d}.png'
    plt.savefig(page_file, dpi=300, bbox_inches='tight')
    plt.savefig(APPENDIX_DIR / f'appendix_correction_page_{page_num + 1:03d}.pdf', bbox_inches='tight')
    plt.close()

print(f"✓ Saved {total_pages} appendix pages to {APPENDIX_DIR}")

# ============================================================================
# PART 2: ERROR COVARIANCE ANALYSIS
# ============================================================================
print("\n\nPART 2: ERROR COVARIANCE ANALYSIS")
print("="*80)

print("\nSTEP 2.1: Extracting valid spectra and errors...")
print("-" * 80)

refl_matrix = []
error_matrix = []

spectrum_column = 'corrected_spectrum' if 'corrected_spectrum' in corrected_table.colnames else 'reflectance_spectrum'
print(f"Using '{spectrum_column}' for covariance calculation")

for row in corrected_table:
    spectrum = row[spectrum_column]

    if 'reflectance_spectrum_err' in row.colnames and row['reflectance_spectrum_err'] is not None:
        error = row['reflectance_spectrum_err']
    else:
        continue

    if (len(spectrum) == 16 and len(error) == 16 and
        not np.any(np.isnan(spectrum)) and not np.any(np.isinf(spectrum)) and
        not np.any(np.isnan(error)) and not np.any(np.isinf(error))):

        refl_matrix.append(np.array(spectrum, dtype=float))
        error_matrix.append(np.array(error, dtype=float))

refl_matrix = np.array(refl_matrix)
error_matrix = np.array(error_matrix)

print(f"✓ Using {len(error_matrix)} valid spectra for covariance")

if len(error_matrix) == 0:
    print("⚠ WARNING: No valid error data - skipping covariance analysis")
else:
    print("\nSTEP 2.2: Computing covariance and correlation matrices...")
    print("-" * 80)

    error_cov = np.cov(error_matrix, rowvar=False)
    error_corr = np.corrcoef(error_matrix, rowvar=False)

    print(f"✓ Computed {error_cov.shape[0]}×{error_cov.shape[1]} matrices")

    print("\nSTEP 2.3: Plotting error correlation matrix...")
    print("-" * 80)

    plt.figure(figsize=(10, 8))
    im_corr = plt.imshow(error_corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    plt.colorbar(im_corr, label='Error Correlation')
    plt.xticks(np.arange(len(GAIA_WAVELENGTHS_NM)), 
               [f'{w:.0f}' for w in GAIA_WAVELENGTHS_NM], rotation=45)
    plt.yticks(np.arange(len(GAIA_WAVELENGTHS_NM)), 
               [f'{w:.0f}' for w in GAIA_WAVELENGTHS_NM])
    plt.title('Error Correlation Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=12)
    plt.ylabel('Wavelength (nm)', fontsize=12)
    plt.grid(False)
    plt.tight_layout()

    corr_plot = PLOTS_DIR / 'error_correlation_matrix.png'
    plt.savefig(corr_plot, dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'error_correlation_matrix.pdf', bbox_inches='tight')
    print(f"✓ Saved: {corr_plot}")
    plt.close()

    print("\nSTEP 2.4: Plotting error covariance matrix...")
    print("-" * 80)

    plt.figure(figsize=(10, 8))
    cov_max = np.max(np.abs(error_cov))
    im_cov = plt.imshow(error_cov, cmap='coolwarm', vmin=-cov_max, vmax=cov_max, aspect='auto')
    plt.colorbar(im_cov, label='Error Covariance')
    plt.xticks(np.arange(len(GAIA_WAVELENGTHS_NM)), 
               [f'{w:.0f}' for w in GAIA_WAVELENGTHS_NM], rotation=45)
    plt.yticks(np.arange(len(GAIA_WAVELENGTHS_NM)), 
               [f'{w:.0f}' for w in GAIA_WAVELENGTHS_NM])
    plt.title('Error Covariance Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Wavelength (nm)', fontsize=12)
    plt.ylabel('Wavelength (nm)', fontsize=12)
    plt.grid(False)
    plt.tight_layout()

    cov_plot = PLOTS_DIR / 'error_covariance_matrix.png'
    plt.savefig(cov_plot, dpi=300, bbox_inches='tight')
    plt.savefig(PLOTS_DIR / 'error_covariance_matrix.pdf', bbox_inches='tight')
    print(f"✓ Saved: {cov_plot}")
    plt.close()

    print("\nSTEP 2.5: Saving covariance matrix...")
    print("-" * 80)

    cov_output = DATA_DIR / 'error_covariance_matrix.npy'
    np.save(cov_output, error_cov)
    print(f"✓ Saved: {cov_output}")

# ============================================================================
# PART 3: ECAS COMPARISON (OPTIONAL)
# ============================================================================
print("\n\nPART 3: ECAS PHOTOMETRY COMPARISON")
print("="*80)

ecas_path = DATA_DIR / 'gbo.ast.ecas.phot' / 'data' / 'ecasmean.tab'

if ecas_path.exists():
    print("\nSTEP 3.1: Loading ECAS photometry data...")
    print("-" * 80)

    try:
        ecas = pd.read_csv(
            ecas_path,
            sep=r"\s+",
            header=None,
            names=[
                "Number", "Name",
                "u", "nu", "b", "nb", "v", "nv", "w", "nw",
                "x", "nx", "y", "ny", "z", "nz", "Class", "Tax"
            ],
            on_bad_lines="skip"
        )
        print(f"✓ Loaded {len(ecas)} ECAS asteroids")

        def ecas_to_reflectance(row, normalize_v=True):
            mags = np.array([row.u, row.b, row.v, row.w, row.x, row.y, row.z], dtype=float)
            mask = ~np.isnan(mags)
            mags_valid = mags[mask]
            wl_valid = ECAS_WAVELENGTHS[mask]
            refl = 10 ** (-0.4 * mags_valid)

            if normalize_v and 2 in np.where(mask)[0]:
                v_idx = np.where(mask)[0].tolist().index(2)
                refl /= refl[v_idx]

            return wl_valid, refl

        print("\nSTEP 3.2: Finding common asteroids...")
        print("-" * 80)

        gaia_names = np.array([str(n).strip().lower() for n in corrected_table['denomination']])
        ecas_names = set(ecas['Name'].str.strip().str.lower())
        common_names = sorted([n for n in set(gaia_names) if n in ecas_names])

        print(f"✓ Found {len(common_names)} common asteroids")

        if len(common_names) > 0:
            print("\nSTEP 3.3: Plotting Gaia vs ECAS comparison...")
            print("-" * 80)

            n_compare = min(12, len(common_names))
            n_cols_comp = 3
            n_rows_comp = (n_compare + n_cols_comp - 1) // n_cols_comp

            fig, axes = plt.subplots(n_rows_comp, n_cols_comp, 
                                    figsize=(15, 4.5*n_rows_comp))
            axes = axes.flatten() if n_compare > 1 else [axes]

            for i, name in enumerate(common_names[:n_compare]):
                ax = axes[i]

                # Gaia data
                mask_gaia = gaia_names == name.lower()
                if not np.any(mask_gaia):
                    continue

                idx_gaia = np.where(mask_gaia)[0][0]
                gaia_original = corrected_table['reflectance_spectrum'][idx_gaia]
                gaia_corrected = corrected_table['corrected_spectrum'][idx_gaia]

                # Normalize to 0.55 μm
                v_idx = np.argmin(np.abs(GAIA_WAVELENGTHS_UM - 0.55))
                gaia_original_norm = gaia_original / gaia_original[v_idx]
                gaia_corrected_norm = gaia_corrected / gaia_corrected[v_idx]

                # ECAS data
                row_ecas = ecas.loc[ecas['Name'].str.strip().str.lower() == name.lower()]
                if not row_ecas.empty:
                    wl_ecas, refl_ecas = ecas_to_reflectance(row_ecas.iloc[0])

                    ax.plot(GAIA_WAVELENGTHS_UM, gaia_original_norm, 'o--', 
                           color='gray', alpha=0.6, label='Original' if i == 0 else '')
                    ax.plot(GAIA_WAVELENGTHS_UM, gaia_corrected_norm, 'o-', 
                           color='black', lw=1.8, label='Corrected' if i == 0 else '')
                    ax.plot(wl_ecas, refl_ecas, 's-', 
                           color='red', lw=1.4, label='ECAS' if i == 0 else '')

                    ax.set_title(name.capitalize(), fontsize=9)
                    ax.grid(alpha=0.3)
                    ax.set_xlim(0.3, 0.65)
                    ax.set_ylim(0.6, 1.5)
                    ax.set_xlabel('Wavelength [μm]', fontsize=8)
                    ax.set_ylabel('Norm. Reflectance', fontsize=8)

            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)

            if n_compare > 0:
                axes[0].legend(fontsize=8)

            plt.tight_layout()
            plt.suptitle('Gaia DR3 vs ECAS Photometry Comparison', fontsize=14, y=1.00)

            ecas_plot = PLOTS_DIR / 'gaia_ecas_comparison.png'
            plt.savefig(ecas_plot, dpi=300, bbox_inches='tight')
            plt.savefig(PLOTS_DIR / 'gaia_ecas_comparison.pdf', bbox_inches='tight')
            print(f"✓ Saved: {ecas_plot}")
            plt.close()

    except Exception as e:
        print(f"⚠ Error loading ECAS data: {e}")
else:
    print("⚠ ECAS data not found - skipping comparison")
    print(f"  Expected location: {ecas_path}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PIPELINE COMPLETE - SUMMARY")
print("="*80)
print(f"\nData directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"\nFiles created:")
print(f"  Data:")
print(f"    - all_types_corrected.pkl")
print(f"    - all_types_corrected.fits (if successful)")
print(f"    - error_covariance_matrix.npy")
print(f"  Results/Plots:")
print(f"    - blue_correction_summary.png/pdf")
print(f"    - error_correlation_matrix.png/pdf")
print(f"    - error_covariance_matrix.png/pdf")
print(f"    - gaia_ecas_comparison.png/pdf (if ECAS data available)")
print(f"  Results/Appendix_Plots:")
print(f"    - appendix_correction_page_001.png/pdf ... page_{total_pages:03d}.png/pdf")
print(f"    - Total: {total_pages} pages covering all {total_asteroids} asteroids")
print("\n" + "="*80)