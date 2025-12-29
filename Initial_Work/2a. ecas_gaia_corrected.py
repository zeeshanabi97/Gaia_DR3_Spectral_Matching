import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
import os

# ===============================================================
# 1. Load Gaia DR3 Corrected Spectra (from your saved FITS file)
# ===============================================================

gaia_path = r"D:\Study\Masters\Sem-3\RSA\Project\Data\s_complex_corrected.fits"
if not os.path.exists(gaia_path):
    raise FileNotFoundError(f"Gaia FITS not found: {gaia_path}")

with fits.open(gaia_path) as hdul:
    data = hdul['CORRECTED_SPECTRA'].data

# Decode names if stored as bytes
gaia_names = np.array([n.decode() if isinstance(n, bytes) else n for n in data['denomination']])

# Define Gaia wavelength grid
GAIA_WAVELENGTHS = np.array([
    0.374, 0.418, 0.462, 0.506, 0.550, 0.594, 0.638, 0.682,
    0.726, 0.770, 0.814, 0.858, 0.902, 0.946, 0.990, 1.034
])

print(f"Loaded Gaia DR3 spectra: {len(gaia_names)} asteroids")

# ===============================================================
# 2. Load ECAS Mean Photometry
# ===============================================================

ecas_path = r"D:\Study\Masters\Sem-3\RSA\Project\Data\gbo.ast.ecas.phot\data\ecasmean.tab"
if not os.path.exists(ecas_path):
    raise FileNotFoundError(f"ECAS file not found: {ecas_path}")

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

ECAS_WAVELENGTHS = np.array([0.34, 0.44, 0.55, 0.70, 0.85, 0.94, 1.04])
print(f"Loaded ECAS data: {len(ecas)} asteroids")

# ===============================================================
# 3. Normalize helper (ECAS reflectance from magnitudes)
# ===============================================================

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

# ===============================================================
# 4. Compare spectra for overlapping asteroid names
# ===============================================================

def plot_combined_spectrum(name, normalize_v=True):
    """
    Plot Gaia (original & corrected) and ECAS reflectance spectra for the same asteroid.
    """
    # --- Gaia data ---
    mask_gaia = np.char.lower(gaia_names) == name.lower()
    if not np.any(mask_gaia):
        print(f"'{name}' not found in Gaia data.")
        return

    idx_gaia = np.where(mask_gaia)[0][0]
    gaia_original = data['original_spectrum'][idx_gaia]
    gaia_corrected = data['corrected_spectrum'][idx_gaia]

    # Normalize Gaia reflectance to 0.55 µm for comparison
    v_idx_gaia = np.argmin(np.abs(GAIA_WAVELENGTHS - 0.55))
    gaia_original_norm = gaia_original / gaia_original[v_idx_gaia]
    gaia_corrected_norm = gaia_corrected / gaia_corrected[v_idx_gaia]

    # --- ECAS data ---
    row_ecas = ecas.loc[ecas['Name'].str.strip().str.lower() == name.lower()]
    if row_ecas.empty:
        print(f"'{name}' not found in ECAS data.")
        return

    wl_ecas, refl_ecas = ecas_to_reflectance(row_ecas.iloc[0], normalize_v=normalize_v)

    # --- Plot ---
    plt.figure(figsize=(8, 5))
    plt.plot(GAIA_WAVELENGTHS, gaia_original_norm, 'o--', color='gray', alpha=0.6, label='Gaia DR3 (Original)')
    plt.plot(GAIA_WAVELENGTHS, gaia_corrected_norm, 'o-', color='black', lw=1.8, label='Gaia DR3 (Corrected)')
    plt.plot(wl_ecas, refl_ecas, 's-', color='red', lw=1.4, label='ECAS Photometry')

    plt.xlabel('Wavelength [μm]')
    plt.ylabel('Normalized Reflectance')
    plt.title(f'{name.capitalize()} — Gaia vs ECAS Spectrum')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.xlim(0.3,0.6)
    plt.show()


# ===============================================================
# 5. Find asteroids present in both datasets
# ===============================================================

gaia_set = set([n.strip().lower() for n in gaia_names])
ecas_set = set(ecas['Name'].str.strip().str.lower())
common_names = sorted(list(gaia_set & ecas_set))

print(f"Common asteroids between Gaia and ECAS: {len(common_names)} found")
print(", ".join(common_names[:15]), "..." if len(common_names) > 15 else "")

# ===============================================================
# 6. Plot ALL common asteroids on one giant subplot
# ===============================================================

def plot_all_combined_spectra(common_names, normalize_v=True, max_cols=4):
    """
    Plot Gaia (original & corrected) and ECAS reflectance for all shared asteroids in one giant figure.
    """
    n = len(common_names)
    n_cols = max_cols
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).flatten()

    for i, name in enumerate(common_names):
        ax = axes[i]
        mask_gaia = np.char.lower(gaia_names) == name.lower()
        if not np.any(mask_gaia):
            continue
        idx_gaia = np.where(mask_gaia)[0][0]
        gaia_original = data['original_spectrum'][idx_gaia]
        gaia_corrected = data['corrected_spectrum'][idx_gaia]

        # Normalize to 0.55 µm
        v_idx_gaia = np.argmin(np.abs(GAIA_WAVELENGTHS - 0.55))
        gaia_original_norm = gaia_original / gaia_original[v_idx_gaia]
        gaia_corrected_norm = gaia_corrected / gaia_corrected[v_idx_gaia]

        # ECAS
        row_ecas = ecas.loc[ecas['Name'].str.strip().str.lower() == name.lower()]
        if row_ecas.empty:
            continue
        wl_ecas, refl_ecas = ecas_to_reflectance(row_ecas.iloc[0], normalize_v=normalize_v)

        # Plot curves
        ax.plot(GAIA_WAVELENGTHS, gaia_original_norm, 'o--', color='gray', alpha=0.6, label='Original' if i == 0 else "")
        ax.plot(GAIA_WAVELENGTHS, gaia_corrected_norm, 'o-', color='black', lw=1.8, label='Corrected' if i == 0 else "")
        ax.plot(wl_ecas, refl_ecas, 's-', color='red', lw=1.4, label='ECAS' if i == 0 else "")

        ax.set_title(name.capitalize(), fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_xlim(0.3, 0.6)
        ax.set_ylim(0.6, 1.5)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.text(0.5, 0.04, 'Wavelength [μm]', ha='center', fontsize=12)
    fig.text(0.04, 0.5, 'Normalized Reflectance', va='center', rotation='vertical', fontsize=12)
    fig.suptitle('Gaia DR3 vs ECAS — Common Asteroids', fontsize=16, y=0.995)
    fig.legend(loc='upper right', frameon=False)
    plt.tight_layout(rect=[0.03, 0.03, 1, 0.96])
    plt.show()


# ===============================================================
# Run it
# ===============================================================

if __name__ == "__main__":
    plot_all_combined_spectra(common_names, normalize_v=True, max_cols=4)
