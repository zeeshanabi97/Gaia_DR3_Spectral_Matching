"""
================================================================================
GRAIN SIZE WORK: COMPLETE INTEGRATED PIPELINE v3.0
================================================================================
Purpose:
1. Extracts all meteorite particulate data from RELAB database
2. Resamples to Gaia wavelengths (PCHIP interpolation)
3. Normalizes at 550 nm
4. Averages by SubType + GrainSize (WITH AVERAGING PLOTS!)
5. Applies domain-adapted noise injection
6. Creates train/test splits
7. Generates comprehensive validation plots

NEW FEATURE v3.0:
- When averaging 2+ spectra: Creates detailed plots showing:
  * TOP: Large plot with averaged spectrum
  * BOTTOM: All individual spectra that were averaged
  * Saved to: Results/Averaging_Details/

Author: Integrated pipeline for grain size analysis
Date: 2025-12-28
Base Directory: D:\Study\Masters\Sem-3\RSA\Project\Grain_Work\Code
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import gridspec
import os
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from sklearn.model_selection import train_test_split
import json
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(r"D:\Study\Masters\Sem-3\RSA\Project\Grain_Work\Code")
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"
AVERAGING_PLOTS_DIR = RESULTS_DIR / "Averaging_Details"  # NEW!
TABLES_DIR = RESULTS_DIR / "Tables"

for directory in [DATA_DIR, RESULTS_DIR, PLOTS_DIR, AVERAGING_PLOTS_DIR, TABLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# RELAB Paths
RELAB_BASE_PATH = Path(r"D:\Study\Masters\Sem-3\RSA\Project\Grain_Work\RelabDatabase2024Dec31")
SAMPLE_CATALOGUE = RELAB_BASE_PATH / 'catalogues' / 'Sample_Catalogue.txt'
SPECTRA_CATALOGUE = RELAB_BASE_PATH / 'catalogues' / 'Spectra_Catalogue.txt'
DATA_FOLDER = RELAB_BASE_PATH / 'data'

# Gaia wavelengths
GAIA_WAVELENGTHS = np.array([
    0.374, 0.418, 0.462, 0.506, 0.550, 0.594, 0.638, 0.682,
    0.726, 0.770, 0.814, 0.858, 0.902, 0.946, 0.990, 1.034
])
GAIA_WAVELENGTHS_NM = GAIA_WAVELENGTHS * 1000

# Noise injection parameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
AUGMENTATION_FACTOR = 10
REAL_GAIA_SNR_MIN = 152.01
REAL_GAIA_SNR_MAX = 3640.98
REAL_GAIA_SNR_MEDIAN = 591.40
REAL_GAIA_SNR_MEAN = 736.76

# BP calibration factors
INV_CORRECTION_FACTORS = {
    0.374: 1.0 / 1.07,
    0.418: 1.0 / 1.05,
    0.462: 1.0 / 1.02,
    0.506: 1.0 / 1.01,
    0.550: 1.0 / 1.00,
}

np.random.seed(RANDOM_STATE)

print("="*80)
print("GRAIN SIZE WORK: COMPLETE INTEGRATED PIPELINE v3.0")
print("="*80)
print(f"Base directory: {BASE_DIR}")
print(f"Data directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"Averaging plots: {AVERAGING_PLOTS_DIR}")
print()

# ============================================================================
# PART 1: RELAB DATA EXTRACTION
# ============================================================================
print("\n" + "="*80)
print("PART 1: RELAB METEORITE DATA EXTRACTION")
print("="*80)

print("\nSTEP 1.1: Loading RELAB catalogues...")
sample_cat = pd.read_csv(SAMPLE_CATALOGUE, delimiter='\t', low_memory=False, encoding='latin-1')
spectra_cat = pd.read_csv(SPECTRA_CATALOGUE, delimiter='\t', low_memory=False, encoding='latin-1')
print(f"✓ Loaded {len(sample_cat)} samples")
print(f"✓ Loaded {len(spectra_cat)} spectra")

print("\nSTEP 1.2: Filtering for particulate meteorites...")
mask = (
    (sample_cat['Source'].str.contains('Met', case=False, na=False)) &
    (sample_cat['Particulate'].fillna('').str.upper() == 'YES') &
    (sample_cat['MinSize'] > 0) &
    (sample_cat['MaxSize'] > 0)
)
grain_size_filtered = sample_cat[mask].copy()
print(f"✓ Found {len(grain_size_filtered)} valid particulate meteorite samples")

print("\nSTEP 1.3: Matching with spectra...")
met_sample_ids = grain_size_filtered['SampleID'].unique()
met_spectra = spectra_cat[spectra_cat['SampleID'].isin(met_sample_ids)].copy()
print(f"✓ Found {len(met_spectra)} spectra")

print("\nSTEP 1.4: Merging data...")
merged_data = met_spectra.merge(grain_size_filtered, on='SampleID', how='left', suffixes=('_spec', '_samp'))
print(f"✓ Merged: {len(merged_data)} spectra with metadata")

print("\nSTEP 1.5: Constructing file paths...")
merged_data['pi_code'] = merged_data['SampleID'].str.split('-').str[1].str.lower()
merged_data['subcode'] = merged_data['SampleID'].str.split('-').str[0].str.lower()
merged_data['file_base'] = merged_data['SpectrumID'].str.lower()
merged_data['full_path_asc'] = (
    str(DATA_FOLDER) + '/' + merged_data['pi_code'] + '/' +
    merged_data['subcode'] + '/' + merged_data['file_base'] + '.asc'
)
print("✓ File paths created")

# Filter for Gaia range
file_list = merged_data.copy()
gaia_range = file_list[
    (file_list['Start'] <= GAIA_WAVELENGTHS_NM[0]) &
    (file_list['Stop'] >= GAIA_WAVELENGTHS_NM[-1])
].copy()
print(f"✓ Filtered to {len(gaia_range)} spectra covering Gaia range")

# Classify weathering
gaia_range['SubType'] = gaia_range['SubType'].fillna('Unknown')
gaia_range['is_weathered'] = gaia_range['SubType'].str.contains('Laser-Irradiated', case=False, na=False)
weathered = gaia_range[gaia_range['is_weathered']].copy()
unweathered = gaia_range[~gaia_range['is_weathered']].copy()
print(f"✓ Weathered: {len(weathered)} | Unweathered: {len(unweathered)}")

# ============================================================================
# PART 2: RESAMPLING & NORMALIZATION
# ============================================================================
print("\n" + "="*80)
print("PART 2: PCHIP RESAMPLING + NORMALIZATION")
print("="*80)

def read_relab_asc_file(filepath):
    """Read RELAB .asc file"""
    try:
        with open(filepath, 'r', encoding='latin-1') as f:
            header_line = f.readline().strip()
            if not header_line: return None, None
            n_points = int(header_line)
            data = []
            for _ in range(n_points):
                line = f.readline().strip()
                if not line: break
                parts = line.split()
                if len(parts) >= 2:
                    wl = float(parts[0])
                    refl = float(parts[1])
                    data.append((wl, refl))
            if len(data) == 0:
                return None, None
            wavelength = np.array([d[0] for d in data])
            reflectance = np.array([d[1] for d in data])
            return wavelength, reflectance
    except Exception:
        return None, None

def resample_to_gaia_pchip(wavelength, reflectance):
    """Resample to Gaia wavelengths using PCHIP"""
    try:
        pchip = PchipInterpolator(wavelength, reflectance, extrapolate=True)
        gaia_reflectance = pchip(GAIA_WAVELENGTHS_NM)
        return gaia_reflectance
    except:
        return None

def normalize_at_550nm(spectrum):
    """Normalize at 550 nm (band index 4)"""
    norm_idx = 4
    norm_value = spectrum[norm_idx]
    if norm_value > 0:
        return spectrum / norm_value
    else:
        return None

def process_spectra(dataframe, label):
    """Process spectra with INDIVIDUAL spectrum tracking for averaging plots"""
    all_spectra_data = []
    
    if len(dataframe) == 0:
        print(f"⚠️ No spectra found for {label}")
        return {}, {}
    
    for idx, row in dataframe.iterrows():
        file_path = row['full_path_asc']
        if not os.path.exists(file_path):
            continue
        
        wl, refl = read_relab_asc_file(file_path)
        if wl is not None:
            gaia_refl = resample_to_gaia_pchip(wl, refl)
            if gaia_refl is not None:
                normalized = normalize_at_550nm(gaia_refl)
                if normalized is not None:
                    subtype_val = row['SubType']
                    if pd.isna(subtype_val):
                        subtype_clean = "Unknown"
                    else:
                        subtype_clean = str(subtype_val).replace('Laser-Irradiated ', '').strip()
                    
                    all_spectra_data.append({
                        'SampleName': row['SampleName'],
                        'SpectrumID': row['SpectrumID'],  # NEW: Track individual spectrum ID
                        'SubType': subtype_clean,
                        'MinSize': row['MinSize'],
                        'MaxSize': row['MaxSize'],
                        'gaia_reflectance': normalized
                    })
    
    print(f"✓ Loaded {len(all_spectra_data)} {label} spectra (PCHIP + normalized)")
    
    if len(all_spectra_data) == 0:
        return {}, {}
    
    # Group by SubType + Grain Size (keep individual spectra for plotting)
    grouped_spectra = {}
    individual_spectra = {}  # NEW: Store individual spectra for averaging plots
    
    for spec in all_spectra_data:
        key = (spec['SubType'], spec['MinSize'], spec['MaxSize'])
        if key not in grouped_spectra:
            grouped_spectra[key] = []
            individual_spectra[key] = []
        grouped_spectra[key].append(spec['gaia_reflectance'])
        individual_spectra[key].append({
            'spectrum': spec['gaia_reflectance'],
            'name': spec['SampleName'],
            'spectrum_id': spec['SpectrumID']
        })
    
    # Average each group
    averaged_spectra = {}
    for key, reflectance_list in grouped_spectra.items():
        subtype, minsize, maxsize = key
        avg_reflectance = np.mean(reflectance_list, axis=0)
        
        averaged_spectra[key] = {
            'subtype': subtype,
            'grain_size': (minsize, maxsize),
            'grain_label': f"{minsize:.0f}-{maxsize:.0f} μm",
            'reflectance': avg_reflectance,
            'n_spectra': len(reflectance_list)
        }
    
    # Group by subtype for main plots
    by_subtype = {}
    for key, data in averaged_spectra.items():
        subtype = data['subtype']
        if subtype not in by_subtype:
            by_subtype[subtype] = []
        by_subtype[subtype].append({
            'grain_size': data['grain_size'],
            'grain_label': data['grain_label'],
            'reflectance': data['reflectance'],
            'n_spectra': data['n_spectra']
        })
    
    for subtype in by_subtype:
        by_subtype[subtype].sort(key=lambda x: x['grain_size'][0])
    
    return by_subtype, individual_spectra

print("\nProcessing unweathered spectra...")
unweathered_by_type, unweathered_individuals = process_spectra(unweathered, "unweathered")

print("\nProcessing weathered spectra...")
weathered_by_type, weathered_individuals = process_spectra(weathered, "weathered")

# ============================================================================
# PART 3: AVERAGING DETAIL PLOTS (NEW!)
# ============================================================================
print("\n" + "="*80)
print("PART 3: GENERATING AVERAGING DETAIL PLOTS")
print("="*80)

def create_averaging_plot(key, individual_data, avg_spectrum, n_spectra, label_prefix):
    """
    Creates a plot showing:
    - TOP: Large averaged spectrum
    - BOTTOM: All individual spectra that were averaged
    """
    if n_spectra < 2:
        return  # Only plot if averaging happened
    
    subtype, minsize, maxsize = key
    grain_label = f"{minsize:.0f}-{maxsize:.0f}μm"
    
    # Create figure with custom layout
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[2, 1, 1], hspace=0.35)
    
    # TOP PANEL: Averaged spectrum (BIG)
    ax_avg = fig.add_subplot(gs[0])
    ax_avg.plot(GAIA_WAVELENGTHS_NM, avg_spectrum, 'o-', linewidth=3.5, markersize=8,
                color='black', label=f'AVERAGED (n={n_spectra})', zorder=10)
    ax_avg.fill_between(GAIA_WAVELENGTHS_NM, avg_spectrum, alpha=0.2, color='gray')
    ax_avg.set_ylabel('Normalized Reflectance', fontsize=13, fontweight='bold')
    ax_avg.set_title(f'{label_prefix} | {subtype} | {grain_label}\nAVERAGED SPECTRUM',
                     fontsize=14, fontweight='bold', pad=15)
    ax_avg.legend(fontsize=11, loc='best')
    ax_avg.grid(True, alpha=0.3, linestyle='--')
    ax_avg.set_xlim(360, 1050)
    
    # BOTTOM PANELS: Individual spectra (SMALL)
    colors = plt.cm.tab20(np.linspace(0, 1, n_spectra))
    
    # Split individuals into two rows if many
    n_cols = min(n_spectra, 4)
    n_rows = 2 if n_spectra > 4 else 1
    
    gs_bottom = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=gs[1:],
                                                   hspace=0.4, wspace=0.3)
    
    for idx, ind_data in enumerate(individual_data):
        row = idx // n_cols
        col = idx % n_cols
        
        if row >= n_rows:  # Safety check
            break
            
        ax_ind = fig.add_subplot(gs_bottom[row, col])
        
        # Plot individual spectrum
        ax_ind.plot(GAIA_WAVELENGTHS_NM, ind_data['spectrum'], 'o-',
                   linewidth=2, markersize=5, color=colors[idx], alpha=0.8)
        
        # Also show averaged as faint background
        ax_ind.plot(GAIA_WAVELENGTHS_NM, avg_spectrum, '--',
                   linewidth=1, color='gray', alpha=0.3, label='Avg')
        
        ax_ind.set_title(f"{ind_data['name']}\n{ind_data['spectrum_id']}",
                        fontsize=8, fontweight='bold')
        ax_ind.grid(True, alpha=0.2, linestyle=':')
        ax_ind.set_xlim(360, 1050)
        ax_ind.tick_params(labelsize=7)
        
        if col == 0:
            ax_ind.set_ylabel('Refl.', fontsize=8)
        if row == n_rows - 1:
            ax_ind.set_xlabel('Wavelength (nm)', fontsize=8)
    
    # Overall title
    fig.suptitle(f'AVERAGING BREAKDOWN: {label_prefix}',
                 fontsize=16, fontweight='bold', y=0.995)
    
    # Save
    safe_filename = f"{label_prefix}_{subtype}_{grain_label}".replace(' ', '_').replace('/', '-')
    save_path = AVERAGING_PLOTS_DIR / f"{safe_filename}_averaging.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path.name}")

# Generate averaging plots for all groups with n≥2
print("\nCreating averaging detail plots (only for n≥2)...")
count_plots = 0

for key, ind_list in unweathered_individuals.items():
    if len(ind_list) >= 2:
        # Find corresponding averaged spectrum
        subtype, minsize, maxsize = key
        for grain_spec in unweathered_by_type.get(subtype, []):
            if grain_spec['grain_size'] == (minsize, maxsize):
                create_averaging_plot(key, ind_list, grain_spec['reflectance'],
                                    grain_spec['n_spectra'], "FRESH")
                count_plots += 1
                break

for key, ind_list in weathered_individuals.items():
    if len(ind_list) >= 2:
        subtype_clean = key[0].replace('Laser-Irradiated ', '')
        search_key = (subtype_clean, key[1], key[2])
        
        for grain_spec in weathered_by_type.get(subtype_clean, []):
            if grain_spec['grain_size'] == (key[1], key[2]):
                create_averaging_plot(key, ind_list, grain_spec['reflectance'],
                                    grain_spec['n_spectra'], "WEATHERED")
                count_plots += 1
                break

print(f"✓ Created {count_plots} averaging detail plots in {AVERAGING_PLOTS_DIR}")

# ============================================================================
# PART 4: MAIN SUMMARY PLOTS
# ============================================================================
print("\n" + "="*80)
print("PART 4: CREATING MAIN SUMMARY PLOTS")
print("="*80)

all_subtypes = sorted(set(list(unweathered_by_type.keys()) + list(weathered_by_type.keys())))
spectra_counts = {}
for st in all_subtypes:
    count = 0
    if st in unweathered_by_type: count += len(unweathered_by_type[st])
    if st in weathered_by_type: count += len(weathered_by_type[st])
    spectra_counts[st] = count

top_subtypes = sorted(all_subtypes, key=lambda x: spectra_counts[x], reverse=True)[:12]
print(f"Plotting top {len(top_subtypes)} subtypes")

n_types = len(top_subtypes)
n_cols = 4
n_rows = max(1, int(np.ceil(n_types / n_cols)))

fig = plt.figure(figsize=(20, 4*n_rows + 1.5))
fig.suptitle('Meteorite Reflectance Spectra (Top Types)\\nNormalized at λ = 0.55 μm | PCHIP Resampled to Gaia DR3 Bands',
             fontsize=18, fontweight='bold', y=0.995,
             bbox=dict(boxstyle='round,pad=0.8', facecolor='lightgray', alpha=0.3, edgecolor='black'))

gs = fig.add_gridspec(n_rows, n_cols, top=0.96, hspace=0.3, wspace=0.25)
axes = []
for i in range(n_rows):
    for j in range(n_cols):
        axes.append(fig.add_subplot(gs[i, j]))
axes = np.array(axes)

colors = plt.cm.viridis(np.linspace(0, 1, 12))

for idx, subtype in enumerate(top_subtypes):
    ax = axes[idx]
    
    if subtype in unweathered_by_type:
        for grain_idx, grain_spec in enumerate(unweathered_by_type[subtype]):
            color = colors[grain_idx % len(colors)]
            ax.plot(GAIA_WAVELENGTHS_NM, grain_spec['reflectance'], 'o-',
                   linewidth=2.5, markersize=6,
                   label=f"Fresh: {grain_spec['grain_label']} (n={grain_spec['n_spectra']})",
                   color=color, alpha=0.8)
    
    if subtype in weathered_by_type:
        for grain_idx, grain_spec in enumerate(weathered_by_type[subtype]):
            color = colors[grain_idx % len(colors)]
            ax.plot(GAIA_WAVELENGTHS_NM, grain_spec['reflectance'], 's--',
                   linewidth=2.5, markersize=6,
                   label=f"Weathered: {grain_spec['grain_label']} (n={grain_spec['n_spectra']})",
                   color=color, alpha=0.6)
    
    ax.set_xlabel('Wavelength (nm)', fontsize=9)
    ax.set_ylabel('Relative Reflectance', fontsize=9)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.4)
    ax.set_title(f"{subtype}", fontsize=10, fontweight='bold')
    
    legend_fontsize = 6.5 if len(ax.get_legend_handles_labels()[1]) < 8 else 5
    ax.legend(fontsize=legend_fontsize, loc='best')
    ax.set_xlim(360, 1050)
    ax.set_ylim(bottom=0)

for idx in range(n_types, len(axes)):
    axes[idx].axis('off')

plt.savefig(PLOTS_DIR / 'relab_gaia_all_meteorites_top12.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: {PLOTS_DIR / 'relab_gaia_all_meteorites_top12.png'}")
plt.close()

# ============================================================================
# PART 5: SAVE NORMALIZED LIBRARY
# ============================================================================
print("\n" + "="*80)
print("PART 5: SAVING NORMALIZED LIBRARY")
print("="*80)

output_records = []

for subtype, grain_specs in unweathered_by_type.items():
    for grain_spec in grain_specs:
        output_records.append({
            'SubType': subtype,
            'GrainSize': grain_spec['grain_label'],
            'Weathering': 'Fresh',
            'n_spectra': grain_spec['n_spectra'],
            **{f"refl_{wl:.0f}nm": refl for wl, refl in zip(GAIA_WAVELENGTHS_NM, grain_spec['reflectance'])}
        })

for subtype, grain_specs in weathered_by_type.items():
    for grain_spec in grain_specs:
        output_records.append({
            'SubType': subtype,
            'GrainSize': grain_spec['grain_label'],
            'Weathering': 'Weathered',
            'n_spectra': grain_spec['n_spectra'],
            **{f"refl_{wl:.0f}nm": refl for wl, refl in zip(GAIA_WAVELENGTHS_NM, grain_spec['reflectance'])}
        })

df_output = pd.DataFrame(output_records)
df_output.to_csv(DATA_DIR / 'relab_gaia_pchip_normalized_averaged.csv', index=False)
print(f"✓ Saved: {DATA_DIR / 'relab_gaia_pchip_normalized_averaged.csv'}")
print(f"  Total records: {len(df_output)}")

# ============================================================================
# PART 6: NOISE INJECTION & TRAIN/TEST SPLIT
# ============================================================================
print("\n" + "="*80)
print("PART 6: NOISE INJECTION & TRAIN/TEST SPLIT")
print("="*80)

# Load covariance matrix
COVARIANCE_PATH = Path(r"D:\Study\Masters\Sem-3\RSA\Project\Initial_Work\Data\error_covariance_matrix.npy")
C_GAIA = np.load(COVARIANCE_PATH)
print(f"✓ Loaded Gaia covariance: {C_GAIA.shape}")

# Compute Cholesky
eigenvalues = np.linalg.eigvalsh(C_GAIA)
if eigenvalues.min() <= 0:
    C_GAIA += np.eye(16) * 1e-10
L_CHOLESKY = np.linalg.cholesky(C_GAIA)

# Scale for SNR matching
reflectance_columns = [f'refl_{int(wl)}nm' for wl in GAIA_WAVELENGTHS_NM]
df_clean = df_output.copy()

baseline_noise_rms = np.sqrt(np.mean(np.diag(C_GAIA)))
spectrum_example = df_clean.iloc[0][reflectance_columns].values.astype(float)
signal_level = np.mean(spectrum_example)
baseline_snr = signal_level / baseline_noise_rms

desired_noise_rms = signal_level / REAL_GAIA_SNR_MEDIAN
snr_scale_factor = desired_noise_rms / baseline_noise_rms
L_CHOLESKY_SCALED = snr_scale_factor * L_CHOLESKY

print(f"✓ SNR scale factor: {snr_scale_factor:.4f}")
print(f"✓ Target median SNR: {REAL_GAIA_SNR_MEDIAN:.0f}")

# Train/test split
stratify_col = None
if 'SubType' in df_clean.columns and df_clean['SubType'].nunique() > 1:
    stratify_col = 'SubType'

try:
    if stratify_col:
        df_train, df_test = train_test_split(
            df_clean, test_size=TEST_SIZE, stratify=df_clean[stratify_col], random_state=RANDOM_STATE
        )
        split_method = f"STRATIFIED ({stratify_col})"
    else:
        raise ValueError("No stratification")
except:
    df_train, df_test = train_test_split(
        df_clean, test_size=TEST_SIZE, shuffle=True, random_state=RANDOM_STATE, stratify=None
    )
    split_method = "RANDOM"

n_train = len(df_train)
n_test = len(df_test)
print(f"✓ Train: {n_train} | Test: {n_test} | Split: {split_method}")

# Noise injection
augmented_rows = []
for idx, row in df_train.iterrows():
    clean_spectrum = row[reflectance_columns].values.astype(float)
    
    spectrum_uncorrected = clean_spectrum.copy()
    BP_BANDS = [0, 1, 2, 3, 4]
    for band_idx in BP_BANDS:
        wavelength_um = GAIA_WAVELENGTHS_NM[band_idx] / 1000.0
        if wavelength_um in INV_CORRECTION_FACTORS:
            spectrum_uncorrected[band_idx] *= INV_CORRECTION_FACTORS[wavelength_um]
    
    for aug_idx in range(AUGMENTATION_FACTOR):
        u = np.random.randn(len(reflectance_columns))
        epsilon = L_CHOLESKY_SCALED @ u
        spectrum_noisy = spectrum_uncorrected + epsilon
        
        augmented_row = row.copy()
        for i, col in enumerate(reflectance_columns):
            augmented_row[col] = spectrum_noisy[i]
        augmented_row['original_idx'] = idx
        augmented_row['augmentation_id'] = aug_idx
        augmented_rows.append(augmented_row)

df_train_noisy = pd.DataFrame(augmented_rows)
df_test_clean = df_test.copy().reset_index(drop=True)

print(f"✓ Generated {len(df_train_noisy)} augmented training spectra")

# Save
df_train_noisy.to_csv(DATA_DIR / 'training_data_noisy.csv', index=False)
df_test_clean.to_csv(DATA_DIR / 'test_data_clean.csv', index=False)
np.save(DATA_DIR / 'cholesky_factor_scaled.npy', L_CHOLESKY_SCALED)
np.save(DATA_DIR / 'gaia_covariance_inverse.npy', np.linalg.inv(C_GAIA))
print(f"✓ Saved training and test data")

# ============================================================================
# PART 7: VALIDATION PLOTS
# ============================================================================
print("\n" + "="*80)
print("PART 7: GENERATING VALIDATION PLOTS")
print("="*80)

# Figure 1: Main validation (4 panels)
fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

# Panel 1: Noise cloud
ax1 = fig.add_subplot(gs[0, 0])
noise_cloud = []
np.random.seed(42)
for _ in range(150):
    u = np.random.randn(len(reflectance_columns))
    epsilon = L_CHOLESKY_SCALED @ u
    spectrum_uncorrected = spectrum_example.copy()
    for band_idx in BP_BANDS:
        wavelength_um = GAIA_WAVELENGTHS_NM[band_idx] / 1000.0
        if wavelength_um in INV_CORRECTION_FACTORS:
            spectrum_uncorrected[band_idx] *= INV_CORRECTION_FACTORS[wavelength_um]
    spectrum_noisy = spectrum_uncorrected + epsilon
    noise_cloud.append(spectrum_noisy)
    ax1.plot(GAIA_WAVELENGTHS_NM, spectrum_noisy, 'r-', alpha=0.08, linewidth=0.8)

ax1.plot(GAIA_WAVELENGTHS_NM, spectrum_example, 'k-', linewidth=3.5, label='Clean RELAB')
ax1.set_xlabel('Wavelength (nm)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Normalized Reflectance', fontsize=11, fontweight='bold')
ax1.set_title('(a) Noise Injection Cloud\\n150 realizations', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)

# Panel 2: Noise amplitude
ax2 = fig.add_subplot(gs[0, 1])
noise_amplitudes = []
for _ in range(2000):
    u = np.random.randn(len(reflectance_columns))
    epsilon = L_CHOLESKY_SCALED @ u
    noise_amplitudes.append(np.linalg.norm(epsilon))
noise_amplitudes = np.array(noise_amplitudes)
ax2.hist(noise_amplitudes, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
mean_amp = np.mean(noise_amplitudes)
ax2.axvline(mean_amp, color='red', linestyle='--', linewidth=2.5, label=f'Mean: {mean_amp:.5f}')
ax2.set_xlabel('Noise Amplitude (L₂ norm)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax2.set_title('(b) Noise Amplitude Distribution', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')

# Panel 3: SNR
ax3 = fig.add_subplot(gs[1, 0])
snr_values = []
for _ in range(2000):
    u = np.random.randn(len(reflectance_columns))
    epsilon = L_CHOLESKY_SCALED @ u
    snr = signal_level / np.std(epsilon)
    snr_values.append(snr)
ax3.hist(snr_values, bins=50, edgecolor='black', alpha=0.7, color='seagreen')
mean_snr = np.mean(snr_values)
ax3.axvline(mean_snr, color='red', linestyle='--', linewidth=2.5, label=f'Mean SNR: {mean_snr:.0f}')
ax3.set_xlabel('Signal-to-Noise Ratio', fontsize=11, fontweight='bold')
ax3.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax3.set_title('(c) SNR Distribution', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_xscale('log')

# Panel 4: Dataset composition
ax4 = fig.add_subplot(gs[1, 1])
categories = ['Training\\n(original)', 'Training\\n(augmented)', 'Test\\n(clean)']
values = [n_train, len(df_train_noisy), n_test]
colors_bars = ['#FF6B6B', '#FF6B6B', '#4ECDC4']
alphas = [0.5, 1.0, 1.0]
for i, (cat, val, col, alp) in enumerate(zip(categories, values, colors_bars, alphas)):
    ax4.bar(i, val, color=col, alpha=alp, edgecolor='black', linewidth=2, width=0.6)
    ax4.text(i, val, f'{int(val)}', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax4.set_ylabel('Number of Spectra', fontsize=11, fontweight='bold')
ax4.set_title('(d) Dataset Composition', fontsize=12, fontweight='bold')
ax4.set_xticks(range(len(categories)))
ax4.set_xticklabels(categories)
ax4.grid(True, alpha=0.3, axis='y')

fig.suptitle('Grain Size Work: Noise Injection Validation', fontsize=16, fontweight='bold', y=0.995)
plt.savefig(PLOTS_DIR / 'validation_main.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {PLOTS_DIR / 'validation_main.png'}")
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PIPELINE COMPLETE!")
print("="*80)
print(f"\n✓ Extracted {len(merged_data)} meteorite spectra from RELAB")
print(f"✓ Processed {len(df_output)} averaged spectra (by SubType + GrainSize)")
print(f"✓ Created {count_plots} averaging detail plots")
print(f"✓ Generated {len(df_train_noisy)} noisy training samples")
print(f"✓ Test set: {len(df_test_clean)} clean spectra")
print(f"\nOutput files:")
print(f"  Data:")
print(f"    - relab_gaia_pchip_normalized_averaged.csv")
print(f"    - training_data_noisy.csv")
print(f"    - test_data_clean.csv")
print(f"    - cholesky_factor_scaled.npy")
print(f"    - gaia_covariance_inverse.npy")
print(f"  Results/Plots:")
print(f"    - relab_gaia_all_meteorites_top12.png")
print(f"    - validation_main.png")
print(f"  Results/Averaging_Details:")
print(f"    - {count_plots} individual averaging breakdown plots")
print("\n" + "="*80)
