# RadioMorphing2

Fast, in-memory Fourier-domain radio-signal interpolation engine for cosmic-ray air showers, featuring `fork` multiprocessing support and a self-contained precomputed `SelectedPlane/` library (`*_fft.hdf5`).

`RadioMorphing2` is an evolution of **RM1** (*Radio morphing: Fast computation of inclined air shower radio emission*, Simon Chiche, Olivier Martineau-Huynh, Matias Tueros, Krijn D. de Vries, *Astropart. Phys.* 184 (2027) 103291, [arXiv:2601.06418](https://arxiv.org/abs/2601.06418)), which built on **Signal Synthesis** (*Synthesis of radio signals from extensive air showers using previously computed microscopic simulations*, M. Tueros, A. Zilles, *J. Instrum.* 16 (2021) P02031, [10.1088/1748-0221/16/02/P02031](https://doi.org/10.1088/1748-0221/16/02/P02031), [arXiv:2008.06454](https://arxiv.org/abs/2008.06454)) and the original **Radio Morphing** method (*Radio Morphing: towards a fast computation of the radio signal from air showers*, A. Zilles et al., *Astropart. Phys.* 114 (2020) 10–21, [10.1016/j.astropartphys.2019.06.001](https://www.sciencedirect.com/science/article/abs/pii/S0927650518302883?via%3Dihub), [arXiv:1811.01750](https://arxiv.org/abs/1811.01750)).

## Overview

`RadioMorphing2` interpolates 3D electric-field traces at arbitrary antenna positions from a library of starshape reference simulations without running external subprocesses or writing temporary files.

### Modules

- `PrecomputeFFTs.py`: Offline `rfft` precomputation (`*_fft.hdf5` companions) and starshape vs. random antenna indexing (`initial_shape`).
- `LibraryLoader.py`: Loads precomputed `SelectedPlane/theta_*/*_fft.hdf5` into memory once via `init_radiomorphing()`. Supports running solely from `*_fft.hdf5` files while still detecting un-precomputed raw `.hdf5` files.
- `PlaneSelection.py`: Selects closest reference zenith/azimuth/plane (`d_sim`) and 4-antenna bracketing quartets (with Ring 0 guard and incomplete-plane cascade).
- `Scaling.py`: Scales and rotates reference spectra (`kE`, geomagnetic `kgeo`, air-density `krho_geo`/`krho_ce`, and Cherenkov cone `kstretch`).
- `Interpolation.py`: 2D angular `(Phi, Omega)` amplitude + circular phase interpolation, $1/R$ distance scaling, and `irfft` back to time domain.
- `XmaxAndAtmosphere.py`: Sibyll 2.3 $X_{\max}$ parameterization (Proton/Iron, with optional fluctuations), Linsley atmosphere integrated via adaptive quadrature (`quad` + `brentq`), and ZHAireS effective refractive index.
- `RadioMorphing2.py`: Main `run_radiomorphing()` entry point (with optional `return_stats=True`).

## Reference Library (`SelectedPlane/`)

`SelectedPlane/theta_*/*_fft.hdf5` contains the precomputed Fourier spectra for the reference simulation planes. Raw `.hdf5` files are not required at runtime.

To precompute FFTs when adding new raw `.hdf5` reference planes:

```bash
python3 PrecomputeFFTs.py SelectedPlane
```

## Requirements

- Python 3
- NumPy
- SciPy
- h5py

## Usage

`RadioMorphing2` can be used directly via `init_radiomorphing()` and `run_radiomorphing()`, or via DC3's `AntennaInterpolator2.py` wrapper inside `DC3/4-DC3EventGenerator/RadioMorphinInterpolator/`.
