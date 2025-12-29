"""
================================================================================
VALIDATION_SUITE.py: COMPREHENSIVE GRAIN SIZE PREDICTION VALIDATION
================================================================================

Validates grain size predictions against multiple independent datasets:

PART 1: Thermal Inertia Validation
  - Uses thermal inertia (TI) as proxy for grain size
  - Low TI (~15-50) → Fine regolith
  - High TI (>600) → Bare rock/boulders
  - Tests if spectral predictions match thermal reality

PART 2: Diameter vs Grain Size Correlation
  - Analyzes grain size trends with asteroid diameter
  - Tests collisional evolution hypothesis
  - Power-law fitting and statistical analysis

PART 3: Taxonomy Validation
  - Tests meteorite type classification accuracy
  - Validates asteroid complex assignment (S/C/X/V)
  - Multi-tier accuracy analysis

PART 4: Combined Multi-Metric Validation
  - Integrates all validation sources
  - Identifies systematic biases
  - Produces comprehensive validation report

Base Directory: D:\Study\Masters\Sem-3\RSA\Project\Grain_Work\Code
Author: Multi-metric validation pipeline
Date: 2025-12-29
Version: 1.2 (Fixed Meteorite Filter)
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from scipy import stats
import requests
import time
import os
import re
import json
import warnings
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(r"D:\Study\Masters\Sem-3\RSA\Project\Grain_Work\Code")
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"
VALIDATION_DIR = RESULTS_DIR / "Validation"
VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

# File paths
GAIA_PICKLE = r"D:\Study\Masters\Sem-3\RSA\Project\Initial_Work\Data\all_types_corrected.pkl"
GAIA_METADATA = r"D:\Study\Masters\Sem-3\RSA\Project\Initial_Work\Data\gaia_dr3_metadata.csv"
RELAB_FILE = DATA_DIR / "relab_gaia_pchip_normalized_averaged.csv"

# Constants
GAIA_WAVELENGTHS_NM = np.array([
    374, 418, 462, 506, 550, 594, 638, 682,
    726, 770, 814, 858, 902, 946, 990, 1034
])

# Memory management
BATCH_SIZE = 50  # Process asteroids in batches to avoid memory crash

print("="*80)
print("VALIDATION SUITE v1.2: COMPREHENSIVE GRAIN SIZE VALIDATION")
print("="*80)
print(f"Base directory: {BASE_DIR}")
print(f"Validation directory: {VALIDATION_DIR}")
print(f"Memory-safe mode: Batch size = {BATCH_SIZE}")
print()

# ============================================================================
# LOAD DATA
# ============================================================================
print("\n" + "="*80)
print("LOADING DATASETS")
print("="*80)

# Load Gaia asteroid data
try:
    df_gaia = pd.read_pickle(GAIA_PICKLE)
    print(f"✓ Loaded Gaia asteroids: {len(df_gaia)} spectra")
except FileNotFoundError:
    print(f"❌ Error: {GAIA_PICKLE} not found!")
    exit()

# Load Gaia metadata
try:
    df_meta = pd.read_csv(GAIA_METADATA)
    print(f"✓ Loaded Gaia metadata: {len(df_meta)} records")
except FileNotFoundError:
    print(f"❌ Error: {GAIA_METADATA} not found!")
    exit()

# Load RELAB library
try:
    df_relab = pd.read_csv(RELAB_FILE)
    print(f"✓ Loaded RELAB library: {len(df_relab)} spectra")
except FileNotFoundError:
    print(f"❌ Error: {RELAB_FILE} not found!")
    exit()

# Extract Gaia data
ids_number = df_gaia['number_mp'].data
ids_name = df_gaia['denomination'].data
spectra_corrected = df_gaia['corrected_spectrum'].data

print(f"\nGaia data shape:")
print(f"  Number of asteroids: {len(ids_number)}")
print(f"  Spectrum shape: {spectra_corrected.shape}")

# ============================================================================
# PREPARE RELAB REFERENCE LIBRARY (FIXED VERSION)
# ============================================================================
print("\n" + "="*80)
print("PREPARING RELAB REFERENCE LIBRARY")
print("="*80)

# Define mineral/ambiguous labels to exclude
MINERAL_EXACT = {'e', 'e7', 'c2', 'cy', 'pyroxene', 'hypersthene', 'troilite', 
                 'olivine', 'feldspar', 'plagioclase', 'chassignite', 'unusual', 'unknown'}

MINERAL_KEYWORDS = ['pyroxene', 'hypersthene', 'troilite', 'olivine', 'feldspar', 
                    'plagioclase', 'orthopyroxene', 'clinopyroxene', 'pigeonite', 
                    'augite', 'diopside', 'chassignite', 'chromite', 'spinel', 'glass']

METEORITE_INDICATORS = ['chondrite', 'achondrite', 'carbonaceous', 'ordinary', 
                        'enstatite', 'aubrite', 'eucrite', 'diogenite', 'howardite',
                        'hed', 'pallasite', 'mesosiderite', 'ureilite', 'lodranite',
                        'iron', 'octahedrite',
                        # ADD meteorite type codes to prevent false removal
                        'h3', 'h4', 'h5', 'h6', 'h7',  # H chondrites
                        'l3', 'l4', 'l5', 'l6', 'l7',  # L chondrites
                        'll3', 'll4', 'll5', 'll6', 'll7',  # LL chondrites
                        'cv3', 'cv', 'co3', 'co', 'cm2', 'cm', 'ci1', 'ci',  # Carbonaceous
                        'cr', 'ck', 'ch', 'cb']

def is_mineral_or_ambiguous(label_name):
    """Returns True if SubType looks like a mineral/ambiguous label.
    
    FIXED VERSION: Does NOT remove valid meteorite codes like L5, H4, CM2, etc.
    """
    if pd.isna(label_name):
        return True
    
    s = str(label_name).strip()
    if not s:
        return True
    
    s_low = s.lower()
    
    # Check if it's a known meteorite type first (PRIORITY CHECK)
    has_meteorite = any(m in s_low for m in METEORITE_INDICATORS)
    if has_meteorite:
        return False  # Keep it - it's a meteorite!
    
    # Exclude exact mineral labels
    if s_low in MINERAL_EXACT:
        return True
    
    # Exclude if contains mineral keywords (and NOT a meteorite)
    has_mineral = any(k in s_low for k in MINERAL_KEYWORDS)
    if has_mineral:
        return True  # Remove - it's a mineral
    
    # Keep everything else (conservative approach)
    return False

# Filter RELAB
before = len(df_relab)
mask_remove = df_relab['SubType'].apply(is_mineral_or_ambiguous)
df_relab_filtered = df_relab[~mask_remove].copy()
after = len(df_relab_filtered)

print(f"Mineral/ambiguous exclusion:")
print(f"  Before: {before}")
print(f"  After: {after}")
print(f"  Removed: {before - after} ({100*(before-after)/max(before,1):.1f}%)")

# Show top removed labels
top_removed = df_relab.loc[mask_remove, 'SubType'].value_counts().head(10)
if len(top_removed) > 0:
    print(f"\nTop removed SubType labels:")
    for k, v in top_removed.items():
        print(f"  {str(k)[:40]:40s}: {v}")

# Show top KEPT labels (diagnostic)
top_kept = df_relab_filtered['SubType'].value_counts().head(15)
if len(top_kept) > 0:
    print(f"\nTop KEPT SubType labels (validation):")
    for k, v in top_kept.items():
        print(f"  {str(k)[:40]:40s}: {v}")

# Require reflectance completeness
relab_cols = [f'refl_{w}nm' for w in GAIA_WAVELENGTHS_NM]
missing_cols = [c for c in relab_cols if c not in df_relab_filtered.columns]
if missing_cols:
    print(f"❌ Error: Missing columns {missing_cols}")
    exit()

df_relab_clean = df_relab_filtered.dropna(subset=relab_cols).copy()
print(f"\n✓ RELAB after reflectance completeness filter: {len(df_relab_clean)} spectra")

if len(df_relab_clean) < 30:
    print("❌ Error: Too few RELAB spectra left after filtering!")
    exit()

# Show grain size distribution
if 'GrainSize' in df_relab_clean.columns:
    print(f"\nGrain size distribution in cleaned RELAB:")
    grain_counts = df_relab_clean['GrainSize'].value_counts()
    for grain, count in grain_counts.head(15).items():
        print(f"  {str(grain):20s}: {count:2d} samples")

# Extract RELAB spectra
X_relab = df_relab_clean[relab_cols].values.astype(float)

# Compute covariance for Mahalanobis distance
print(f"\nComputing RELAB covariance matrix...")
cov_matrix = np.cov(X_relab, rowvar=False)
try:
    inv_cov = np.linalg.inv(cov_matrix)
except np.linalg.LinAlgError:
    inv_cov = np.linalg.pinv(cov_matrix)
print(f"✓ Covariance matrix computed")

# ============================================================================
# PART 1: THERMAL INERTIA VALIDATION
# ============================================================================
print("\n" + "="*80)
print("PART 1: THERMAL INERTIA VALIDATION")
print("="*80)
print("Goal: Validate spectral grain size predictions using thermal inertia")
print("="*80)

# Step 1.1: Generate thermal inertia ground truth
print("\nSTEP 1.1: Generating thermal inertia ground truth list...")

thermal_data = [
    # Fine regolith (TI < 200)
    {'Number': 1, 'Name': 'Ceres', 'ThermalInertia': 15, 'Source': 'Delbo+2007'},
    {'Number': 4, 'Name': 'Vesta', 'ThermalInertia': 30, 'Source': 'Delbo+2007'},
    {'Number': 8, 'Name': 'Flora', 'ThermalInertia': 20, 'Source': 'Delbo+2007'},
    {'Number': 15, 'Name': 'Eunomia', 'ThermalInertia': 40, 'Source': 'Delbo+2007'},
    {'Number': 19, 'Name': 'Fortuna', 'ThermalInertia': 45, 'Source': 'Delbo+2007'},
    {'Number': 21, 'Name': 'Lutetia', 'ThermalInertia': 20, 'Source': 'Ali-Lagoa+2014'},
    {'Number': 433, 'Name': 'Eros', 'ThermalInertia': 150, 'Source': 'Mueller+2007'},
    {'Number': 1036, 'Name': 'Ganymed', 'ThermalInertia': 140, 'Source': 'Delbo+2007'},
    {'Number': 1943, 'Name': 'Anteros', 'ThermalInertia': 130, 'Source': 'Delbo+2007'},
    
    # Mixed/coarse regolith (200 < TI < 600)
    {'Number': 1580, 'Name': 'Betulia', 'ThermalInertia': 400, 'Source': 'Harris+2016'},
    {'Number': 1620, 'Name': 'Geographos', 'ThermalInertia': 340, 'Source': 'Delbo+2007'},
    {'Number': 1862, 'Name': 'Apollo', 'ThermalInertia': 200, 'Source': 'Delbo+2007'},
    {'Number': 2062, 'Name': 'Aten', 'ThermalInertia': 500, 'Source': 'Harris+2016'},
    {'Number': 101955, 'Name': 'Bennu', 'ThermalInertia': 310, 'Source': 'Emery+2014'},
    {'Number': 162173, 'Name': 'Ryugu', 'ThermalInertia': 300, 'Source': 'Wada+2018'},
    
    # Rocky/bare surface (TI > 600)
    {'Number': 25143, 'Name': 'Itokawa', 'ThermalInertia': 750, 'Source': 'Mueller+2005'},
    {'Number': 1865, 'Name': 'Cerberus', 'ThermalInertia': 800, 'Source': 'Delbo+2007'},
    {'Number': 2100, 'Name': 'Ra-Shalom', 'ThermalInertia': 900, 'Source': 'Delbo+2007'},
    {'Number': 33342, 'Name': '1998 WT24', 'ThermalInertia': 1000, 'Source': 'Harris+2016'},
    {'Number': 54509, 'Name': 'YORP', 'ThermalInertia': 1200, 'Source': 'Delbo+2007'},
    {'Number': 1566, 'Name': 'Icarus', 'ThermalInertia': 700, 'Source': 'Harris+2016'},
]

df_thermal_truth = pd.DataFrame(thermal_data)
thermal_truth_file = VALIDATION_DIR / 'thermal_inertia_ground_truth.csv'
df_thermal_truth.to_csv(thermal_truth_file, index=False)

print(f"✓ Created thermal inertia ground truth: {len(df_thermal_truth)} asteroids")
print(f"  Fine regolith (TI<200): {(df_thermal_truth['ThermalInertia']<200).sum()}")
print(f"  Mixed regolith (200-600): {((df_thermal_truth['ThermalInertia']>=200) & (df_thermal_truth['ThermalInertia']<600)).sum()}")
print(f"  Rocky surface (TI≥600): {(df_thermal_truth['ThermalInertia']>=600).sum()}")
print(f"  Note: NEAs (Eros, Itokawa, etc.) likely NOT in Gaia mag<15 dataset")

# Step 1.2: Match asteroids and predict grain size
print("\nSTEP 1.2: Matching asteroids and predicting grain size...")

# Create lookup dictionaries for faster matching
num_lookup = {str(int(n)): i for i, n in enumerate(ids_number) if pd.notna(n)}
name_lookup = defaultdict(list)
for i, name in enumerate(ids_name):
    name_lower = str(name).lower().strip()
    if name_lower not in ['', 'nan']:
        name_lookup[name_lower].append(i)

print(f"  Created lookup: {len(num_lookup)} number entries, {len(name_lookup)} name entries")

thermal_results = []
found_count = 0

for idx, trow in df_thermal_truth.iterrows():
    target_name = str(trow['Name']).lower().strip()
    target_num = str(int(trow['Number'])) if pd.notna(trow['Number']) else None
    
    match_idx = -1
    match_method = None
    
    # Try number match first (most reliable)
    if target_num and target_num in num_lookup:
        match_idx = num_lookup[target_num]
        match_method = "NUMBER"
    
    # Try exact name match
    if match_idx == -1 and target_name in name_lookup:
        match_idx = name_lookup[target_name][0]
        match_method = "NAME_EXACT"
    
    # Try substring match
    if match_idx == -1:
        for name_key, indices in name_lookup.items():
            if target_name in name_key or name_key in target_name:
                match_idx = indices[0]
                match_method = "NAME_SUBSTRING"
                break
    
    if match_idx != -1:
        try:
            # Extract spectrum
            spec_val = spectra_corrected[match_idx]
            
            if np.isnan(spec_val).any():
                print(f"  {trow['Name']:15s}: Spectrum has NaNs. Skipping.")
                continue
            
            # Compute Mahalanobis distance
            diff = X_relab - spec_val
            left_term = np.dot(diff, inv_cov)
            dist_sq = np.sum(left_term * diff, axis=1)
            distances = np.sqrt(dist_sq)
            
            best_k = np.argmin(distances)
            match_meteorite = df_relab_clean.iloc[best_k]
            
            thermal_results.append({
                'Name': trow['Name'],
                'Number': trow['Number'],
                'Measured_ThermalInertia': trow['ThermalInertia'],
                'TI_Source': trow['Source'],
                'Predicted_GrainSize': match_meteorite['GrainSize'],
                'Predicted_Meteorite': match_meteorite['SubType'],
                'Mahalanobis_Distance': distances[best_k],
                'Match_Method': match_method
            })
            
            found_count += 1
            print(f"  {trow['Name']:15s} → {match_meteorite['GrainSize']:15s} (TI={trow['ThermalInertia']:.1f}, {match_method})")
        except Exception as e:
            print(f"  {trow['Name']:15s}: ERROR - {e}")
    else:
        print(f"  {trow['Name']:15s}: NOT FOUND (num={target_num}, name={target_name})")

print(f"\n✓ Matched {found_count}/{len(df_thermal_truth)} asteroids")
print(f"  (NEAs are expected to be missing from mag<15 dataset)")

if len(thermal_results) == 0:
    print("⚠ No thermal inertia matches found. Skipping Part 1.")
    df_thermal_results = None
else:
    df_thermal_results = pd.DataFrame(thermal_results)
    thermal_results_file = VALIDATION_DIR / 'thermal_inertia_validation_results.csv'
    df_thermal_results.to_csv(thermal_results_file, index=False)
    print(f"✓ Saved: {thermal_results_file}")
    
    # Step 1.3: Visualize thermal inertia validation
    print("\nSTEP 1.3: Creating thermal inertia validation plots...")
    
    # Define grain size order for plotting
    grain_order = ['1-50 μm', '<10 μm', '10-45 μm', '25-45 μm', '45-75 μm', '45-125 μm', '63-125 μm',
                   '75-125 μm', '125-250 μm', '125-500 μm', '150-500 μm', '250-500 μm', '500-1000 μm', 
                   '>1000 μm', 'Slab', 'Rock']
    plot_order = [g for g in grain_order if g in df_thermal_results['Predicted_GrainSize'].unique()]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Boxplot with thermal zones
    ax = axes[0]
    
    if len(plot_order) > 0:
        sns.boxplot(x='Predicted_GrainSize', y='Measured_ThermalInertia', 
                    data=df_thermal_results, order=plot_order, palette='coolwarm',
                    boxprops=dict(alpha=0.5), ax=ax)
        sns.stripplot(x='Predicted_GrainSize', y='Measured_ThermalInertia',
                      data=df_thermal_results, order=plot_order, color='black',
                      size=8, jitter=True, ax=ax)
        
        # Add thermal zones
        ax.axhspan(0, 50, color='blue', alpha=0.1, label='Fine Regolith Zone (TI<50)')
        ax.axhspan(200, 1500, color='red', alpha=0.1, label='Rocky/Bedrock Zone (TI>200)')
        
        # Annotate points
        for i, row in df_thermal_results.iterrows():
            if row['Predicted_GrainSize'] in plot_order:
                x_pos = plot_order.index(row['Predicted_GrainSize'])
                ax.text(x_pos + 0.15, row['Measured_ThermalInertia'], 
                       row['Name'], fontsize=7, rotation=0)
        
        ax.set_yscale('log')
        ax.set_title(f'Thermal Inertia Validation (N={len(df_thermal_results)})', 
                    fontsize=14, fontweight='bold')
        ax.set_ylabel('Thermal Inertia (TIU)', fontsize=12)
        ax.set_xlabel('Predicted Grain Size', fontsize=12)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(loc='upper right')
    
    # Plot 2: Scatter with trend
    ax = axes[1]
    
    # Map grain sizes to numeric values
    grain_map = {'1-50 μm': 25.5, '<10 μm': 5, '10-45 μm': 27.5, '25-45 μm': 35, 
                 '45-75 μm': 60, '45-125 μm': 85, '63-125 μm': 94, '75-125 μm': 100,
                 '125-250 μm': 187.5, '125-500 μm': 312.5, '250-500 μm': 375,
                 '150-500 μm': 325, '500-1000 μm': 750, '>1000 μm': 2000,
                 'Slab': 10000, 'Rock': 100000}
    df_thermal_results['GrainSize_Numeric'] = df_thermal_results['Predicted_GrainSize'].map(grain_map)
    
    scatter = ax.scatter(df_thermal_results['GrainSize_Numeric'], 
                        df_thermal_results['Measured_ThermalInertia'],
                        c=df_thermal_results['Mahalanobis_Distance'],
                        cmap='viridis_r', s=100, alpha=0.7, edgecolor='black')
    
    # Add labels
    for i, row in df_thermal_results.iterrows():
        if pd.notna(row['GrainSize_Numeric']):
            ax.text(row['GrainSize_Numeric']*1.1, row['Measured_ThermalInertia'],
                   row['Name'], fontsize=8, va='center')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Predicted Grain Size (μm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Measured Thermal Inertia (TIU)', fontsize=12, fontweight='bold')
    ax.set_title('Grain Size vs Thermal Inertia', fontsize=14, fontweight='bold')
    ax.grid(True, which='both', alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Mahalanobis Distance (lower = better match)')
    
    plt.tight_layout()
    thermal_plot_file = VALIDATION_DIR / 'thermal_inertia_validation_plot.png'
    plt.savefig(thermal_plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {thermal_plot_file}")
    plt.close()

# ============================================================================
# PART 2: DIAMETER vs GRAIN SIZE CORRELATION (MEMORY-SAFE)
# ============================================================================
print("\n" + "="*80)
print("PART 2: DIAMETER vs GRAIN SIZE CORRELATION")
print("="*80)
print("Goal: Test if grain size correlates with asteroid diameter")
print("="*80)

print("\nSTEP 2.1: Predicting grain size for all Gaia asteroids...")
print(f"  Processing {len(ids_number)} asteroids in batches (batch size={BATCH_SIZE})...")

# BATCH PROCESSING to avoid memory crash
all_predictions = []

for batch_start in range(0, len(ids_number), BATCH_SIZE):
    batch_end = min(batch_start + BATCH_SIZE, len(ids_number))
    
    for i in range(batch_start, batch_end):
        try:
            spec = spectra_corrected[i]
            
            if np.isnan(spec).any():
                continue
            
            # Compute Mahalanobis distance
            diff = X_relab - spec
            left_term = np.dot(diff, inv_cov)
            dist_sq = np.sum(left_term * diff, axis=1)
            distances = np.sqrt(dist_sq)
            
            best_k = np.argmin(distances)
            match = df_relab_clean.iloc[best_k]
            
            all_predictions.append({
                'number_mp': ids_number[i],
                'denomination': str(ids_name[i]),
                'predicted_grainsize': match['GrainSize'],
                'predicted_meteorite': match['SubType'],
                'mahalanobis_dist': distances[best_k]
            })
        except Exception as e:
            print(f"    Warning: Error processing asteroid {i}: {e}")
            continue
    
    print(f"  Batch {batch_start+1}-{batch_end}: {len(all_predictions)} total predictions")

df_predictions = pd.DataFrame(all_predictions)
print(f"\n✓ Predicted grain size for {len(df_predictions)} asteroids")

# Check if JPL diameter cache exists
jpl_cache_file = VALIDATION_DIR / 'jpl_diameter_cache.csv'

if jpl_cache_file.exists():
    print(f"\n✓ Found existing JPL diameter cache: {jpl_cache_file}")
    df_diameters = pd.read_csv(jpl_cache_file)
    print(f"  Loaded {len(df_diameters)} cached diameters")
    
    # Check which asteroids are missing
    cached_numbers = set(df_diameters['number_mp'].values)
    requested_numbers = set(df_predictions['number_mp'].dropna().astype(int).values)
    missing_numbers = requested_numbers - cached_numbers
    
    if len(missing_numbers) > 0:
        print(f"  Found {len(missing_numbers)} asteroids not in cache")
        print(f"  Fetching missing diameters from JPL SBDB API...")
        
        new_diameters = []
        failed = []
        
        for idx, num in enumerate(sorted(missing_numbers)):
            url = f"https://ssd-api.jpl.nasa.gov/sbdb.api?sstr={num}&phys-par=1"
            
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    
                    if 'phys_par' in data and data['phys_par']:
                        for param in data['phys_par']:
                            if param['name'] == 'diameter':
                                diam = float(param['value'])
                                new_diameters.append({
                                    'number_mp': num,
                                    'diameter_km': diam
                                })
                                break
                else:
                    failed.append(num)
            except Exception as e:
                failed.append(num)
            
            if (idx + 1) % 50 == 0:
                print(f"    Processed {idx+1}/{len(missing_numbers)} new asteroids...")
            
            time.sleep(0.2)  # Be nice to NASA
        
        # Append new diameters to cache
        if len(new_diameters) > 0:
            df_new_diameters = pd.DataFrame(new_diameters)
            df_diameters = pd.concat([df_diameters, df_new_diameters], ignore_index=True)
            df_diameters = df_diameters.drop_duplicates(subset='number_mp', keep='last')
            df_diameters.to_csv(jpl_cache_file, index=False)
            print(f"  ✓ Added {len(new_diameters)} new diameters to cache")
            print(f"  ✓ Updated cache: {jpl_cache_file}")
        
        if len(failed) > 0:
            print(f"  ⚠ Failed to retrieve: {len(failed)} asteroids (likely no diameter data)")
    else:
        print(f"  ✓ All requested asteroids found in cache!")

else:
    print("\nSTEP 2.2: Fetching diameters from JPL SBDB API...")
    print(f"  No cache found. Creating new cache at: {jpl_cache_file}")
    print("  This may take several minutes...")
    
    diameters = []
    failed = []
    
    for idx, row in df_predictions.iterrows():
        num = int(row['number_mp']) if pd.notna(row['number_mp']) else None
        
        if num is None:
            continue
        
        url = f"https://ssd-api.jpl.nasa.gov/sbdb.api?sstr={num}&phys-par=1"
        
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                
                if 'phys_par' in data and data['phys_par']:
                    for param in data['phys_par']:
                        if param['name'] == 'diameter':
                            diam = float(param['value'])
                            diameters.append({
                                'number_mp': num,
                                'diameter_km': diam
                            })
                            break
            else:
                failed.append(num)
        except Exception as e:
            failed.append(num)
        
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx+1}/{len(df_predictions)} asteroids...")
        
        time.sleep(0.2)  # Be nice to NASA
    
    df_diameters = pd.DataFrame(diameters)
    
    # Save cache
    df_diameters.to_csv(jpl_cache_file, index=False)
    print(f"\n✓ Retrieved diameters for {len(df_diameters)} asteroids")
    print(f"✓ Saved cache: {jpl_cache_file}")
    print(f"  Failed to retrieve: {len(failed)} (likely no diameter data in SBDB)")

# Merge predictions with diameters
df_diameter_grain = df_predictions.merge(df_diameters, on='number_mp', how='inner')
print(f"\n✓ Final dataset: {len(df_diameter_grain)} asteroids with both diameter and grain size")

diameter_grain_file = VALIDATION_DIR / 'diameter_vs_grainsize.csv'
df_diameter_grain.to_csv(diameter_grain_file, index=False)
print(f"✓ Saved: {diameter_grain_file}")

if len(df_diameter_grain) > 0:
    print("\nSTEP 2.3: Statistical correlation analysis...")
    
    # Map grain sizes to numeric values
    grain_map = {'1-50 μm': 25.5, '<10 μm': 5, '10-45 μm': 27.5, '25-45 μm': 35,
                 '45-75 μm': 60, '45-125 μm': 85, '63-125 μm': 94, '75-125 μm': 100,
                 '125-250 μm': 187.5, '125-500 μm': 312.5, '250-500 μm': 375,
                 '150-500 μm': 325, '500-1000 μm': 750, '>1000 μm': 2000,
                 'Slab': 10000, 'Rock': 100000, '20-250 μm': 135,
                 '25-125 μm': 75, '45-63 μm': 54, '100-200 μm': 150,
                 '200-370 μm': 285, '75-150 μm': 112.5, '45-90 μm': 67.5}
    df_diameter_grain['grainsize_microns'] = df_diameter_grain['predicted_grainsize'].map(grain_map)
    
    # Drop rows where grain size couldn't be mapped
    df_diameter_grain = df_diameter_grain.dropna(subset=['grainsize_microns'])
    
    if len(df_diameter_grain) == 0:
        print("  ⚠ No valid grain size mappings found. Skipping correlation analysis.")
        corr_spearman, p_spearman, slope, r_value = None, None, None, None
    else:
        # Log-transform
        df_diameter_grain['log_diameter'] = np.log10(df_diameter_grain['diameter_km'])
        df_diameter_grain['log_grain'] = np.log10(df_diameter_grain['grainsize_microns'])
        
        # Spearman correlation (non-parametric)
        corr_spearman, p_spearman = stats.spearmanr(df_diameter_grain['diameter_km'], 
                                                     df_diameter_grain['grainsize_microns'])
        print(f"  Spearman Correlation: r={corr_spearman:.3f}, p-value={p_spearman:.2e}")
        
        # Pearson correlation (log-log)
        corr_pearson, p_pearson = stats.pearsonr(df_diameter_grain['log_diameter'],
                                                  df_diameter_grain['log_grain'])
        print(f"  Pearson Correlation (log-log): r={corr_pearson:.3f}, p-value={p_pearson:.2e}")
        
        # Power law fit
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            df_diameter_grain['log_diameter'], df_diameter_grain['log_grain'])
        print(f"  Power Law Fit: Grain ∝ Diameter^{slope:.2f}")
        print(f"  R²={r_value**2:.3f}, p-value={p_value:.2e}")
        
        print("\nSTEP 2.4: Creating diameter vs grain size plots...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Scatter with power law fit
        ax = axes[0]
        scatter = ax.scatter(df_diameter_grain['diameter_km'],
                            df_diameter_grain['grainsize_microns'],
                            c=df_diameter_grain['mahalanobis_dist'],
                            cmap='viridis_r', s=50, alpha=0.7,
                            edgecolor='k', linewidth=0.5)
        
        # Power law fit line
        x_fit = np.logspace(np.log10(df_diameter_grain['diameter_km'].min()),
                           np.log10(df_diameter_grain['diameter_km'].max()), 100)
        y_fit = 10**(intercept + slope * np.log10(x_fit))
        ax.plot(x_fit, y_fit, 'r--', linewidth=2, 
               label=f'Power Law: x^{slope:.2f} (R²={r_value**2:.2f})')
        
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Asteroid Diameter (km)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Grain Size (μm)', fontsize=12, fontweight='bold')
        ax.set_title(f'Diameter vs Grain Size (N={len(df_diameter_grain)})\n' +
                    f'Spearman r={corr_spearman:.2f}, p={p_spearman:.2e}',
                    fontsize=14, fontweight='bold')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=10)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Mahalanobis Distance')
        
        # Plot 2: Boxplot by size bins
        ax = axes[1]
        df_diameter_grain['size_bin'] = pd.cut(df_diameter_grain['diameter_km'],
                                               bins=[0, 10, 50, 100, 300, 1000],
                                               labels=['<10 km', '10-50 km', '50-100 km',
                                                      '100-300 km', '>300 km'])
        
        # Remove empty bins
        valid_bins = df_diameter_grain['size_bin'].value_counts().index
        df_diameter_grain_filtered = df_diameter_grain[df_diameter_grain['size_bin'].isin(valid_bins)]
        
        if len(df_diameter_grain_filtered) > 0:
            sns.boxplot(data=df_diameter_grain_filtered, x='size_bin', y='grainsize_microns',
                       ax=ax, palette='coolwarm')
            ax.set_yscale('log')
            ax.set_xlabel('Asteroid Diameter Bin', fontsize=12, fontweight='bold')
            ax.set_ylabel('Predicted Grain Size (μm)', fontsize=12, fontweight='bold')
            ax.set_title('Grain Size Distribution by Size Bin', fontsize=14, fontweight='bold')
            ax.grid(True, which='both', alpha=0.3, axis='y')
        
        plt.tight_layout()
        diameter_plot_file = VALIDATION_DIR / 'diameter_vs_grainsize_plot.png'
        plt.savefig(diameter_plot_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {diameter_plot_file}")
        plt.close()

else:
    print("\n⚠ No diameter data available. Skipping correlation analysis.")
    corr_spearman, p_spearman, slope, r_value = None, None, None, None

# ============================================================================
# PART 3: TAXONOMY VALIDATION (MEMORY-SAFE - REUSES PART 2 RESULTS!)
# ============================================================================
print("\n" + "="*80)
print("PART 3: TAXONOMY VALIDATION")
print("="*80)
print("Goal: Test meteorite type classification accuracy")
print("="*80)

# Define taxonomy mapping
COMPLEX_MAPPING = {
    # S-complex
    'S': 'S-complex', 'Sa': 'S-complex', 'Sq': 'S-complex', 'Sr': 'S-complex',
    'Sv': 'S-complex', 'Sw': 'S-complex', 'Sk': 'S-complex', 'Sl': 'S-complex',
    'K': 'S-complex', 'L': 'S-complex', 'Ld': 'S-complex', 'Q': 'S-complex',
    'R': 'S-complex', 'A': 'S-complex',
    
    # C-complex
    'C': 'C-complex', 'Cb': 'C-complex', 'Cg': 'C-complex', 'Cgh': 'C-complex',
    'Ch': 'C-complex', 'B': 'C-complex',
    
    # X-complex
    'X': 'X-complex', 'Xe': 'X-complex', 'Xc': 'X-complex', 'Xk': 'X-complex',
    'M': 'X-complex', 'Mk': 'X-complex', 'Me': 'X-complex', 'E': 'X-complex',
    'Ek': 'X-complex', 'Eek': 'X-complex',
    
    # V-type
    'V': 'V-type',
    
    # Primitive
    'P': 'Primitive', 'D': 'Primitive', 'T': 'Primitive', 'Pe': 'Primitive',
    'Dp': 'Primitive',
    
    # Other
    'O': 'Other', 'Z': 'Other', 'U': 'Other'
}

def classify_meteorite_enhanced(subtype):
    """Enhanced meteorite classification with bug fixes."""
    s = str(subtype).lower().strip()
    
    # Iron meteorites first (prevents CO false match)
    if 'octahedrite' in s or ('iron' in s and 'stony' not in s):
        if 'octahedrite' in s:
            return ('Iron', 'Iron', 'Octahedrite', 'Metal meteorite')
        return ('Iron', 'Iron', 'Iron', 'Metal meteorite')
    
    # Achondrites - HED
    if 'howardite' in s:
        return ('Achondrite', 'HED', 'Howardite', 'Basaltic breccia from Vesta')
    if 'eucrite' in s:
        return ('Achondrite', 'HED', 'Eucrite', 'Basaltic crust from Vesta')
    if 'diogenite' in s:
        return ('Achondrite', 'HED', 'Diogenite', 'Plutonic cumulate from Vesta')
    
    # Achondrites - Primitive
    if 'ureilite' in s:
        return ('Achondrite', 'Primitive', 'Ureilite', 'Carbon-rich primitive achondrite')
    if 'acapulcoite' in s or 'acapulco' in s:
        return ('Achondrite', 'Primitive', 'Acapulcoite', 'Partially melted S-type')
    if 'lodranite' in s:
        return ('Achondrite', 'Primitive', 'Lodranite', 'Partially melted S-type')
    if 'winonaite' in s:
        return ('Achondrite', 'Primitive', 'Winonaite', 'Silicate-metal assemblage')
    if 'brachinite' in s:
        return ('Achondrite', 'Primitive', 'Brachinite', 'Olivine-rich achondrite')
    if 'aubrite' in s or ('enstatite' in s and 'achondrite' in s):
        return ('Achondrite', 'Aubrite', 'Aubrite', 'Enstatite achondrite (E-type)')
    
    # Stony-irons
    if 'pallasite' in s:
        return ('Stony-Iron', 'Pallasite', 'Pallasite', 'Olivine-metal mixture')
    if 'mesosiderite' in s:
        return ('Stony-Iron', 'Mesosiderite', 'Mesosiderite', 'Basalt-metal mixture')
    
    # Carbonaceous chondrites
    if 'carbonaceous' in s or 'tagish' in s:
        if 'ci' in s or 'c1' in s or 'ivuna' in s:
            return ('Chondrite', 'Carbonaceous', 'CI', 'Most primitive, aqueous alteration')
        if 'cm' in s or 'c2' in s or 'mighei' in s:
            return ('Chondrite', 'Carbonaceous', 'CM', 'Aqueous alteration, phyllosilicates')
        if 'cv' in s or 'c3' in s or 'vigarano' in s:
            return ('Chondrite', 'Carbonaceous', 'CV', 'Oxidized, CAIs, chondrules')
        if 'co' in s or 'ornans' in s:
            return ('Chondrite', 'Carbonaceous', 'CO', 'Small chondrules, oxidized')
        if 'cr' in s or 'renazzo' in s:
            return ('Chondrite', 'Carbonaceous', 'CR', 'Metal-rich carbonaceous')
        if 'ck' in s or 'karoonda' in s:
            return ('Chondrite', 'Carbonaceous', 'CK', 'Oxidized, metamorphosed')
        if 'ch' in s and 'achondrite' not in s:
            return ('Chondrite', 'Carbonaceous', 'CH', 'High metal carbonaceous')
        if 'cb' in s:
            return ('Chondrite', 'Carbonaceous', 'CB', 'Bencubbin-like')
        return ('Chondrite', 'Carbonaceous', 'C-ung', 'Ungrouped carbonaceous')
    
    # Check for carbonaceous groups without "carbonaceous" keyword
    c_groups = [('ci', 'CI'), ('cm', 'CM'), ('cv', 'CV'), ('co', 'CO'),
                ('cr', 'CR'), ('ck', 'CK')]
    for token, group in c_groups:
        if token in s and 'achondrite' not in s:
            return ('Chondrite', 'Carbonaceous', group, f'{group} chondrite')
    
    # Ordinary chondrites
    if 'ordinary' in s:
        if 'll' in s:
            for i in range(3, 8):
                if f'll{i}' in s or f'll {i}' in s:
                    return ('Chondrite', 'Ordinary', f'LL{i}', 'Low-iron, low-metal OC')
            return ('Chondrite', 'Ordinary', 'LL', 'Low-iron, low-metal OC')
        if 'l' in s and 'll' not in s:
            for i in range(3, 8):
                if f'l{i}' in s or f'l {i}' in s:
                    return ('Chondrite', 'Ordinary', f'L{i}', 'Low-iron ordinary chondrite')
            return ('Chondrite', 'Ordinary', 'L', 'Low-iron ordinary chondrite')
        if 'h' in s:
            for i in range(3, 8):
                if f'h{i}' in s or f'h {i}' in s:
                    return ('Chondrite', 'Ordinary', f'H{i}', 'High-iron ordinary chondrite')
            return ('Chondrite', 'Ordinary', 'H', 'High-iron ordinary chondrite')
        return ('Chondrite', 'Ordinary', 'OC-ung', 'Ungrouped ordinary chondrite')
    
    # Check for ordinary chondrite groups
    oc_groups = [('h3', 'H3'), ('h4', 'H4'), ('h5', 'H5'), ('h6', 'H6'), ('h7', 'H7'),
                 ('l3', 'L3'), ('l4', 'L4'), ('l5', 'L5'), ('l6', 'L6'), ('l7', 'L7'),
                 ('ll3', 'LL3'), ('ll4', 'LL4'), ('ll5', 'LL5'), ('ll6', 'LL6'), ('ll7', 'LL7')]
    for token, group in oc_groups:
        if token in s:
            letter = ''.join(c for c in group if c.isalpha())
            desc_map = {'H': 'High-iron OC', 'L': 'Low-iron OC', 'LL': 'Low-iron, low-metal OC'}
            return ('Chondrite', 'Ordinary', group, desc_map.get(letter, 'OC'))
    
    # Enstatite chondrites
    if 'enstatite' in s and 'achondrite' not in s:
        if 'eh' in s:
            return ('Chondrite', 'Enstatite', 'EH', 'High-iron enstatite chondrite')
        if 'el' in s:
            return ('Chondrite', 'Enstatite', 'EL', 'Low-iron enstatite chondrite')
        return ('Chondrite', 'Enstatite', 'E-ung', 'Enstatite chondrite')
    
    # Other chondrites
    if 'rumuruti' in s or 'r-chondrite' in s:
        return ('Chondrite', 'Rumuruti', 'R', 'Rumuruti chondrite (oxidized)')
    if 'k-chondrite' in s or 'kakangari' in s:
        return ('Chondrite', 'K-group', 'K', 'K-chondrite')
    
    # Ungrouped/Unknown
    if 'anomalous' in s or 'ungrouped' in s:
        return ('Ungrouped', 'Anomalous', 'UNG', 'Ungrouped/anomalous meteorite')
    
    return ('Unknown', 'Unknown', 'UNK', 'Classification unclear from name')

def map_to_asteroid_complex(superclass, class_type, subclass):
    """Map meteorite classification to asteroid complex."""
    if class_type == 'HED':
        return 'V'
    if class_type == 'Carbonaceous':
        return 'C'
    if class_type == 'Ordinary':
        return 'S'
    if class_type in ['Enstatite', 'Aubrite']:
        return 'X'
    if superclass == 'Iron':
        return 'X'
    if superclass == 'Stony-Iron':
        return 'S'
    if class_type == 'Primitive':
        if subclass == 'Ureilite':
            return 'C'
        return 'S'
    if class_type == 'Rumuruti':
        return 'S'
    if superclass == 'Unknown':
        return 'Unknown'
    return 'Other'

print("\nSTEP 3.1: Classifying meteorites...")
print("  ✓ REUSING spectral matches from Part 2 (saves memory & time)...")

# REUSE predictions from Part 2 to avoid redundant computation!
taxonomy_results = []
for i, pred_row in df_predictions.iterrows():
    try:
        # Get the SubType from Part 2 predictions
        subtype = pred_row['predicted_meteorite']
        superclass, class_type, subclass, notes = classify_meteorite_enhanced(subtype)
        complex_pred = map_to_asteroid_complex(superclass, class_type, subclass)
        
        taxonomy_results.append({
            'number_mp': pred_row['number_mp'],
            'PredictedSubType': subtype,
            'SuperClass': superclass,
            'Class': class_type,
            'SubClass': subclass,
            'Notes': notes,
            'PredictedComplex': complex_pred
        })
    except Exception as e:
        print(f"    Warning: Error classifying row {i}: {e}")
        continue
    
    if (i+1) % 50 == 0:
        print(f"  Classified {i+1}/{len(df_predictions)} asteroids...")

df_taxonomy = pd.DataFrame(taxonomy_results)
print(f"\n✓ Generated {len(df_taxonomy)} taxonomy predictions")

print("\nSTEP 3.2: Merging with Gaia taxonomy...")

# Find taxonomy column in metadata
key = 'number_mp' if 'number_mp' in df_meta.columns else 'source_id'
df_final = df_taxonomy.merge(df_meta, on=key, how='inner')

gaia_col = None
for c in ['class', 'spectral_complex', 'complex', 'taxon']:
    if c in df_final.columns:
        gaia_col = c
        break

if gaia_col is None:
    print("⚠ Warning: Could not find Gaia taxonomy column")
    print("  Available columns:", df_final.columns.tolist()[:20])
    print("  Skipping taxonomy validation...")
    df_final = None
else:
    print(f"✓ Using Gaia taxonomy column: '{gaia_col}'")
    print(f"✓ Merged dataset size: {len(df_final)}")
    
    # Map Gaia taxonomy to complex
    df_final['GaiaComplex'] = df_final[gaia_col].map(COMPLEX_MAPPING).fillna('Other')
    
    print("\nSTEP 3.3: Classification summary...")
    
    print(f"\nSuperClasses:")
    for sc, count in df_final['SuperClass'].value_counts().sort_values(ascending=False).items():
        pct = count / len(df_final) * 100
        print(f"  {sc:15s}: {count:3d} ({pct:5.1f}%)")
    
    print(f"\nClasses (top 10):")
    for cls, count in df_final['Class'].value_counts().sort_values(ascending=False).head(10).items():
        pct = count / len(df_final) * 100
        print(f"  {cls:20s}: {count:3d} ({pct:5.1f}%)")
    
    print(f"\nComplexes:")
    for comp, count in df_final['PredictedComplex'].value_counts().sort_values(ascending=False).items():
        pct = count / len(df_final) * 100
        print(f"  {comp:15s}: {count:3d} ({pct:5.1f}%)")
    
    print("\nSTEP 3.4: Three-tier accuracy analysis...")
    
    # Tier 1: Strict 4-class (S, C, X, V)
    strict_classes = ['S', 'C', 'X', 'V']
    df_strict = df_final[
        df_final['PredictedComplex'].isin(strict_classes) &
        df_final[gaia_col].isin(strict_classes)
    ].copy()
    
    if len(df_strict) > 0:
        y_true_strict = df_strict[gaia_col].values
        y_pred_strict = df_strict['PredictedComplex'].values
        acc_strict = accuracy_score(y_true_strict, y_pred_strict)
        cm_strict = confusion_matrix(y_true_strict, y_pred_strict, labels=strict_classes)
        
        print(f"\n1. STRICT 4-CLASS (S, C, X, V):")
        print(f"  Sample size: {len(df_strict)}")
        print(f"  Accuracy: {acc_strict:.2%}")
    else:
        print(f"\n1. STRICT 4-CLASS: No samples available")
        acc_strict = 0
        cm_strict = None
    
    # Tier 2: Complex-level (including Unknown)
    df_complex_all = df_final.copy()
    pred_to_gaia = {'S': 'S-complex', 'C': 'C-complex', 'X': 'X-complex',
                    'V': 'V-type', 'P': 'Primitive', 'Other': 'Other',
                    'Unknown': 'Unknown'}
    df_complex_all['PredictedComplexMapped'] = df_complex_all['PredictedComplex'].map(pred_to_gaia)
    
    y_true_all = df_complex_all['GaiaComplex'].values
    y_pred_all = df_complex_all['PredictedComplexMapped'].values
    acc_complex_all = accuracy_score(y_true_all, y_pred_all)
    
    print(f"\n2. COMPLEX-LEVEL (Including Unknowns):")
    print(f"  Sample size: {len(df_complex_all)}")
    print(f"  Accuracy: {acc_complex_all:.2%}")
    
    # Tier 3: Complex-level (excluding Unknown)
    df_complex_clean = df_final[df_final['PredictedComplex'] != 'Unknown'].copy()
    df_complex_clean['PredictedComplexMapped'] = df_complex_clean['PredictedComplex'].map(pred_to_gaia)
    
    y_true_clean = df_complex_clean['GaiaComplex'].values
    y_pred_clean = df_complex_clean['PredictedComplexMapped'].values
    labels_present_clean = sorted(set(y_true_clean) | set(y_pred_clean))
    acc_complex_clean = accuracy_score(y_true_clean, y_pred_clean)
    cm_complex_clean = confusion_matrix(y_true_clean, y_pred_clean, labels=labels_present_clean)
    
    print(f"\n3. COMPLEX-LEVEL (Excluding Unknowns):")
    print(f"  Sample size: {len(df_complex_clean)}")
    print(f"  Accuracy: {acc_complex_clean:.2%}")
    print(f"  Improvement: {(acc_complex_clean - acc_complex_all)*100:.1f}%")
    
    # Save results
    taxonomy_results_file = VALIDATION_DIR / 'taxonomy_validation_results.csv'
    df_final.to_csv(taxonomy_results_file, index=False)
    print(f"\n✓ Saved: {taxonomy_results_file}")
    
    print("\nSTEP 3.5: Creating taxonomy validation plots...")
    
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Plot 1: Tier 1 confusion matrix
    if len(df_strict) > 0 and cm_strict is not None:
        ax1 = fig.add_subplot(gs[0, 0])
        sns.heatmap(cm_strict, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=strict_classes, yticklabels=strict_classes,
                   cbar_kws={'label': 'Count'})
        ax1.set_xlabel('Predicted', fontweight='bold')
        ax1.set_ylabel('True (Gaia)', fontweight='bold')
        ax1.set_title(f'Tier 1: Strict 4-Class\n(N={len(df_strict)}, Acc={acc_strict:.1%})',
                     fontsize=11, fontweight='bold')
    
    # Plot 2: Tier 3 confusion matrix
    ax2 = fig.add_subplot(gs[0, 1])
    sns.heatmap(cm_complex_clean, annot=True, fmt='d', cmap='Greens', ax=ax2,
               xticklabels=labels_present_clean, yticklabels=labels_present_clean,
               cbar_kws={'label': 'Count'})
    ax2.set_xlabel('Predicted Complex', fontweight='bold')
    ax2.set_ylabel('True Complex (Gaia)', fontweight='bold')
    ax2.set_title(f'Tier 3: Complex-Level Clean\n(N={len(df_complex_clean)}, Acc={acc_complex_clean:.1%})',
                 fontsize=11, fontweight='bold')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    # Plot 3: Gaia type distribution
    ax3 = fig.add_subplot(gs[0, 2])
    gaia_counts = df_final[gaia_col].value_counts().sort_values(ascending=True).head(15)
    y_pos = np.arange(len(gaia_counts))
    ax3.barh(y_pos, gaia_counts.values, color='purple', alpha=0.6)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(gaia_counts.index, fontsize=8)
    ax3.set_xlabel('Count', fontweight='bold')
    ax3.set_title(f'Gaia Type Distribution\n(Top 15, Total N={len(df_final)})',
                 fontsize=11, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    
    # Plot 4: SuperClass pie chart
    ax4 = fig.add_subplot(gs[1, 0])
    super_counts = df_final['SuperClass'].value_counts().head(8)
    colors_super = plt.cm.Set3(np.linspace(0, 1, len(super_counts)))
    wedges, texts, autotexts = ax4.pie(super_counts.values, labels=super_counts.index,
                                        autopct='%1.1f%%', colors=colors_super, startangle=90)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(8)
    ax4.set_title('Meteorite SuperClass', fontsize=11, fontweight='bold')
    
    # Plot 5: Predicted Complex distribution
    ax5 = fig.add_subplot(gs[1, 1])
    pred_counts = df_final['PredictedComplex'].value_counts()
    colors_pred = {'S': 'red', 'C': 'gray', 'X': 'gold', 'V': 'green',
                  'P': 'brown', 'Other': 'purple', 'Unknown': 'pink'}
    bar_colors = [colors_pred.get(x, 'blue') for x in pred_counts.index]
    ax5.bar(pred_counts.index, pred_counts.values, color=bar_colors, alpha=0.7)
    ax5.set_xlabel('Asteroid Complex', fontweight='bold')
    ax5.set_ylabel('Count', fontweight='bold')
    ax5.set_title('Predicted Complex Distribution', fontsize=11, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)
    ax5.tick_params(axis='x', rotation=45)
    
    # Plot 6: Accuracy across tiers
    ax6 = fig.add_subplot(gs[1, 2])
    acc_labels = ['Tier 1\n(4-Class)', 'Tier 2\n(w/ Unknown)', 'Tier 3\n(Clean)']
    acc_values = [acc_strict, acc_complex_all, acc_complex_clean]
    sample_sizes = [len(df_strict), len(df_complex_all), len(df_complex_clean)]
    
    bars = ax6.bar(acc_labels, acc_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.7)
    for i, (bar, size) in enumerate(zip(bars, sample_sizes)):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc_values[i]:.1%}\n(n={size})',
                ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    ax6.set_ylabel('Accuracy', fontweight='bold')
    ax6.set_title('Accuracy Across Tiers', fontsize=11, fontweight='bold')
    ax6.set_ylim(0, max(acc_values)*1.3 if max(acc_values) > 0 else 1)
    ax6.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    taxonomy_plot_file = VALIDATION_DIR / 'taxonomy_validation_plot.png'
    plt.savefig(taxonomy_plot_file, dpi=200, bbox_inches='tight')
    print(f"✓ Saved: {taxonomy_plot_file}")
    plt.close()

# ============================================================================
# PART 4: COMBINED VALIDATION SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PART 4: COMBINED VALIDATION SUMMARY")
print("="*80)

summary_report = {
    "validation_suite_version": "1.2 (Fixed Meteorite Filter)",
    "date": pd.Timestamp.now().isoformat(),
    "datasets": {
        "gaia_asteroids": len(df_gaia),
        "relab_library": len(df_relab_clean),
        "total_predictions": len(all_predictions)
    },
    "thermal_inertia_validation": {
        "ground_truth_size": len(df_thermal_truth),
        "matched_asteroids": found_count,
        "fine_regolith": int((df_thermal_truth['ThermalInertia']<200).sum()),
        "coarse_regolith": int(((df_thermal_truth['ThermalInertia']>=200) & (df_thermal_truth['ThermalInertia']<600)).sum()),
        "rocky_surface": int((df_thermal_truth['ThermalInertia']>=600).sum())
    },
    "diameter_correlation": {
        "asteroids_with_diameter": len(df_diameters) if 'df_diameters' in locals() else 0,
        "spearman_r": float(corr_spearman) if corr_spearman is not None else None,
        "spearman_p": float(p_spearman) if p_spearman is not None else None,
        "power_law_exponent": float(slope) if slope is not None else None,
        "power_law_r2": float(r_value**2) if r_value is not None else None
    },
    "taxonomy_validation": {
        "total_classified": len(df_taxonomy),
        "tier1_strict_accuracy": float(acc_strict) if 'acc_strict' in locals() and df_final is not None else None,
        "tier1_sample_size": len(df_strict) if 'df_strict' in locals() and df_final is not None else 0,
        "tier2_complex_accuracy": float(acc_complex_all) if 'acc_complex_all' in locals() and df_final is not None else None,
        "tier3_complex_clean_accuracy": float(acc_complex_clean) if 'acc_complex_clean' in locals() and df_final is not None else None
    }
}

summary_file = VALIDATION_DIR / 'validation_summary.json'
with open(summary_file, 'w') as f:
    json.dump(summary_report, f, indent=2)

print(f"\n✓ Saved validation summary: {summary_file}")

print("\n" + "="*80)
print("VALIDATION SUMMARY")
print("="*80)

print(f"\nDatasets:")
print(f"  Gaia asteroids: {summary_report['datasets']['gaia_asteroids']}")
print(f"  RELAB library: {summary_report['datasets']['relab_library']}")
print(f"  Total predictions: {summary_report['datasets']['total_predictions']}")

print(f"\nThermal Inertia Validation:")
print(f"  Ground truth asteroids: {summary_report['thermal_inertia_validation']['ground_truth_size']}")
print(f"  Successfully matched: {summary_report['thermal_inertia_validation']['matched_asteroids']}")
print(f"  (NEAs expected to be missing from mag<15 dataset)")

if corr_spearman is not None:
    print(f"\nDiameter Correlation:")
    print(f"  Asteroids with diameter: {summary_report['diameter_correlation']['asteroids_with_diameter']}")
    print(f"  Spearman correlation: r={summary_report['diameter_correlation']['spearman_r']:.3f}, " +
          f"p={summary_report['diameter_correlation']['spearman_p']:.2e}")
    print(f"  Power law: Grain ∝ Diameter^{summary_report['diameter_correlation']['power_law_exponent']:.2f} " +
          f"(R²={summary_report['diameter_correlation']['power_law_r2']:.3f})")

if df_final is not None:
    print(f"\nTaxonomy Validation:")
    print(f"  Total classified: {summary_report['taxonomy_validation']['total_classified']}")
    if summary_report['taxonomy_validation']['tier1_strict_accuracy'] is not None:
        print(f"  Tier 1 (Strict 4-class): {summary_report['taxonomy_validation']['tier1_strict_accuracy']:.1%} " +
              f"(n={summary_report['taxonomy_validation']['tier1_sample_size']})")
    if summary_report['taxonomy_validation']['tier2_complex_accuracy'] is not None:
        print(f"  Tier 2 (With Unknown): {summary_report['taxonomy_validation']['tier2_complex_accuracy']:.1%}")
    if summary_report['taxonomy_validation']['tier3_complex_clean_accuracy'] is not None:
        print(f"  Tier 3 (Clean): {summary_report['taxonomy_validation']['tier3_complex_clean_accuracy']:.1%}")

print(f"\nAll validation results saved to: {VALIDATION_DIR}")
print("="*80 + "\n")

print("🎯 VALIDATION SUITE COMPLETE!")
print("\nGenerated files:")
print(f"  • thermal_inertia_ground_truth.csv")
print(f"  • thermal_inertia_validation_results.csv")
print(f"  • thermal_inertia_validation_plot.png")
print(f"  • jpl_diameter_cache.csv (reusable for future runs)")
print(f"  • diameter_vs_grainsize.csv")
print(f"  • diameter_vs_grainsize_plot.png")
print(f"  • taxonomy_validation_results.csv")
print(f"  • taxonomy_validation_plot.png")
print(f"  • validation_summary.json")
print("="*80)
