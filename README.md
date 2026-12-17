# foasalsa

PyTorch implementation of microphone array to First-Order Ambisonics (FOA) conversion and SALSA feature extraction.

## Installation

Python 3.10 or newer.

```bash
pip install .
```

## Usage

```python
from foasalsa import FoaConverter, FoaSalsa

converter = FoaConverter(sample_rate=24000)
foa = converter.convert(audio, mics)

cutoff = min(9000, converter.recommended_spatial_cutoff(mics))
salsa = FoaSalsa(sample_rate=24000, spatial_max_hz=cutoff)
features = salsa.compute(foa)
```

- `audio`: microphone recordings, shape `[N, C, T]`.
- `mics`: microphone coordinates in meters, shape `[C, 3]`.
- `foa`: FOA audio, shape `[N, 4, T]`.
- `features`: SALSA features, shape `[N, 7, F, frames]`.

FOA uses ACN/SN3D ordering (W, Y, Z, X). The first four SALSA channels contain log-power spectrograms, while the remaining three contain EIV components in X, Y, Z order.

## Implementation decisions

### FOA conversion

I used a frequency-dependent regularized least-squares encoder. Microphone responses are approximated using a set of far-field plane waves, and an encoding matrix is fitted to map these responses to FOA coefficients.

The implementation assumes synchronized omnidirectional microphones and free-field propagation.

For planar arrays, the component perpendicular to the microphone plane cannot be uniquely recovered. SVD is used to identify the observable spatial subspace.

### SALSA

The implementation follows the main steps described in the paper:

- STFT and multichannel log-power spectrograms.
- Spatial covariance estimation over seven time frames.
- Principal eigenvector extraction and normalization.
- Magnitude and coherence tests.

The default parameters are a sample rate of 24 kHz, FFT size of 512, hop length of 300, magnitude threshold of 1.5 and coherence threshold of 5.

All 257 frequency bins are retained. The noise-floor update coefficients are implementation choices rather than an exact reproduction of the authors' implementation.

## Experiments

```bash
python -m foasalsa.examples outputs
```

The experiments use a planar square array with four microphones and a side length of 5 cm. Six plots are generated.

### Single and simultaneous sources

Two simultaneous sources at different frequencies were successfully distinguished:

| Frequency | True azimuth | Estimated azimuth | Error |
|---|---:|---:|---:|
| 750 Hz | 35° | 34.63° | 0.37° |
| 1500 Hz | -65° | -67.39° | 2.39° |

This illustrates the frequency alignment between spectral and spatial features.

### Overlapping sources

Two coherent sources at 750 Hz, arriving from 0° and 90°, produced an estimated direction of 45°. The coherence test did not reject this mixture.

For independent overlapping signals, evaluated directly in ideal FOA, only 41 out of 660 magnitude-valid bins passed the coherence test, compared to 660 out of 660 for a single source.

### Noise

Five independent realizations of white noise were evaluated for each input SNR.

| SNR (dB) | Angular MAE (deg) | Coverage (%) |
|---:|---:|---:|
| -30 | 18.42 | 3.3 |
| -20 | 15.32 | 5.3 |
| -10 | 5.48 | 100 |
| 0 | 1.71 | 100 |
| 10 | 0.46 | 100 |
| 20 | 0.37 | 100 |
| 40 | 0.37 | 100 |

MAE is measured on valid time frames at the known source frequency. Coverage indicates the fraction of these frames with nonzero directional features.

### Frequency limitations

The frequency sweep showed increasing directional errors at higher frequencies:

| Frequency | MAE |
|---|---:|
| 750 Hz | 0.37° |
| 1500 Hz | 1.60° |
| 2250 Hz | 4.18° |
| 3000 Hz | 9.36° |
| 4500 Hz | 128.97° |

I added an optional array-specific spatial cutoff based on the maximum microphone separation. For this array, the recommended cutoff is approximately 2425 Hz.

It masks unreliable high-frequency directional features without changing the log-power spectrograms.

### Continuous signals

The magnitude test assumes that the initial frames contain background noise. In the continuous-tone experiment, its default setting rejected all evaluated directional features.

Disabling the magnitude test restored 100% coverage for the clean signal, but reduces protection against noise.

## Development experiments

The `experiments/` directory contains scripts used during
the development and validation of the package.

- `examples.py` — initial synthetic experiments involving
  single and simultaneous sources, coherent overlap and noise.
- `audit.py` — additional investigation of continuous signals,
  frequency limitations and the coherence test.

These scripts were retained to document the experimental
development process. Their imports were updated after
restructuring the project into an installable package.

The final examples are available through `foasalsa.examples`.

## Tests

```bash
pip install ".[test]"
python -m pytest
```

## Conclusions

SALSA preserves spectral and directional information within the same time-frequency representation. It can distinguish simultaneous sources when they occupy different frequency bins, while coherent overlapping sources can produce misleading directional estimates.

The quality of the FOA conversion depends on microphone geometry and frequency. Frequency masking reduces the use of unreliable spatial information but does not correct the underlying encoding errors.

The implementation was evaluated on synthetic signals. Real microphone calibration, reverberation, near-field sources and downstream SELD performance were not evaluated.

AI assistance was used during implementation. The experiments and validation were executed locally.