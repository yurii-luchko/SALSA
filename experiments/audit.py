import math

import torch

from foasalsa import FoaConverter, FoaSalsa
from .examples import make_array, make_source, measure_direction


SR = 24000


def test_continuous_signal():
    print("\n===== CONTINUOUS SIGNAL =====")

    t = torch.arange(SR) / SR
    s = torch.sin(2 * math.pi * 750 * t)

    angle = math.radians(35)

    foa = torch.stack([
        s,
        s * math.sin(angle),
        torch.zeros_like(s),
        s * math.cos(angle)
    ]).unsqueeze(0)

    for threshold in [1.5, None]:
        salsa = FoaSalsa(
            magnitude_threshold=threshold
        )

        features = salsa.compute(foa)

        estimate, error, coverage = measure_direction(
            features, 750, 35
        )

        print(
            f"Magnitude threshold={threshold} | "
            f"DOA={estimate:.2f} | "
            f"MAE={error:.2f} | "
            f"Coverage={coverage:.1f}%"
        )

        assert torch.isfinite(features).all()

        if threshold is None:
            assert coverage == 100
            assert error < 0.1


def test_frequency_sweep():
    print("\n===== FREQUENCY SWEEP =====")

    mics = make_array()
    converter = FoaConverter()

    cutoff = min(
        9000,
        converter.recommended_spatial_cutoff(mics)
    )

    print(f"Recommended cutoff: {cutoff:.2f} Hz")

    frequencies = [
        93.75,
        187.5,
        375,
        750,
        1500,
        2250,
        3000,
        4500,
        6000,
        7500,
        9000,
        9750
    ]

    audio = torch.cat([
        make_source(mics, f, 35)
        for f in frequencies
    ], dim=0)

    foa = converter.convert(audio, mics)

    original = FoaSalsa().compute(foa)

    filtered = FoaSalsa(
        spatial_max_hz=cutoff
    ).compute(foa)

    for i, frequency in enumerate(frequencies):
        _, old_error, old_coverage = measure_direction(
            original[i:i + 1],
            frequency,
            35
        )

        _, new_error, new_coverage = measure_direction(
            filtered[i:i + 1],
            frequency,
            35
        )

        print(
            f"{frequency:>8.2f} Hz | "
            f"Original MAE={old_error:>7.2f}, "
            f"coverage={old_coverage:>5.1f}% | "
            f"Filtered MAE={new_error:>7.2f}, "
            f"coverage={new_coverage:>5.1f}%"
        )

    freq = torch.fft.rfftfreq(512, d=1 / SR)

    # Spectrogram channels must remain unchanged.
    torch.testing.assert_close(
        original[:, :4],
        filtered[:, :4]
    )

    # Spatial features below the cutoff must remain unchanged.
    torch.testing.assert_close(
        original[:, 4:, freq <= cutoff],
        filtered[:, 4:, freq <= cutoff]
    )

    # Spatial features above the cutoff must be zero.
    assert torch.count_nonzero(
        filtered[:, 4:, freq > cutoff]
    ).item() == 0

    print("Frequency masking checks: PASSED")


def test_independent_overlap():
    print("\n===== INDEPENDENT OVERLAP =====")

    generator = torch.Generator().manual_seed(42)

    signals = torch.randn(2, SR, generator=generator)

    spectrum = torch.fft.rfft(signals)
    freq = torch.fft.rfftfreq(SR, d=1 / SR)

    band = (freq >= 500) & (freq <= 1500)

    signals = torch.fft.irfft(
        spectrum * band,
        n=SR
    )

    signals = signals / (
        signals.square().mean(-1, keepdim=True).sqrt()
    )

    signals[:, :int(0.15 * SR)] = 0

    s1, s2 = signals
    zero = torch.zeros_like(s1)

    single = torch.stack([
        s1, zero, zero, s1
    ])

    overlap = torch.stack([
        s1 + s2, zero, zero, s1 - s2
    ])

    foa = torch.stack([single, overlap])

    salsa = FoaSalsa()

    x = salsa._stft(foa)
    r = salsa._covariance(x)

    values = torch.linalg.eigvalsh(r)

    magnitude = salsa._magnitude_mask(x)

    coherence = (
        values[..., -1]
        > 5 * values[..., -2].clamp_min(salsa.eps)
    )

    freq = torch.fft.rfftfreq(512, d=1 / SR)

    band = (freq >= 500) & (freq <= 1500)

    for i, name in enumerate(["Single", "Overlap"]):
        mag = magnitude[i, band, 30:60]
        coh = coherence[i, band, 30:60]

        total = mag.sum().item()
        passed = (mag & coh).sum().item()

        percentage = 100 * passed / max(total, 1)

        print(
            f"{name}: "
            f"Magnitude passed={total}, "
            f"Both passed={passed}, "
            f"Coherence pass rate={percentage:.1f}%"
        )


def test_silence_without_magnitude():
    print("\n===== SILENCE WITHOUT MAGNITUDE TEST =====")

    foa = torch.zeros(2, 4, 2400)

    salsa = FoaSalsa(
        magnitude_threshold=None
    )

    features = salsa.compute(foa)

    assert torch.isfinite(features).all()
    assert torch.count_nonzero(features[:, 4:]) == 0

    print("Silence check: PASSED")


if __name__ == "__main__":
    test_continuous_signal()
    test_frequency_sweep()
    test_independent_overlap()
    test_silence_without_magnitude()

    print("\n===== AUDIT COMPLETE =====")
