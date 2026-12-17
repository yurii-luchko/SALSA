import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from foasalsa import FoaConverter, FoaSalsa


SR = 24000
N_FFT = 512
HOP = 300


def make_array():
    return torch.tensor([
        [-0.025, -0.025, 0.0],
        [-0.025,  0.025, 0.0],
        [ 0.025, -0.025, 0.0],
        [ 0.025,  0.025, 0.0]
    ])


def make_source(mics, frequency, azimuth):
    a = math.radians(azimuth)

    direction = mics.new_tensor([
        math.cos(a),
        math.sin(a),
        0.0
    ])

    t = torch.arange(SR, dtype=mics.dtype) / SR
    t = t[None, :] + (mics @ direction)[:, None] / 343.0

    signal = torch.sin(2 * math.pi * frequency * t)

    return (signal * (t >= 0.15)).unsqueeze(0)


def run_pipeline(audio, mics):
    converter = FoaConverter(sample_rate=SR)
    foa = converter.convert(audio, mics)

    cutoff = min(
        9000,
        converter.recommended_spatial_cutoff(mics)
    )

    salsa = FoaSalsa(
        sample_rate=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        spatial_max_hz=cutoff
    )

    return salsa.compute(foa)


def measure_direction(features, frequency, expected=None):
    k = round(frequency * N_FFT / SR)

    vectors = features[:, 4:, k, 30:60]
    valid = vectors.norm(dim=1) > 0.5

    angles = torch.rad2deg(
        torch.atan2(vectors[:, 1], vectors[:, 0])
    )

    coverage = valid.float().mean().item() * 100
    angles = angles[valid]

    if not angles.numel():
        return float("nan"), float("nan"), coverage

    radians = torch.deg2rad(angles)

    estimate = math.degrees(math.atan2(
        radians.sin().mean().item(),
        radians.cos().mean().item()
    ))

    error = float("nan")

    if expected is not None:
        error = (
            (angles - expected + 180) % 360 - 180
        ).abs().mean().item()

    return estimate, error, coverage


def plot_features(features, title, path):
    data = features[0].detach().cpu()

    kmax = int(2500 * N_FFT / SR)
    data = data[:, :kmax + 1]

    df = SR / N_FFT
    dt = HOP / SR

    extent = [
        -dt / 2,
        (data.shape[-1] - 0.5) * dt,
        -df / 2,
        (kmax + 0.5) * df
    ]

    fig, axes = plt.subplots(
        3, 1, figsize=(9, 7), sharex=True
    )

    names = ["W log-power", "EIV X", "EIV Y"]

    for ax, channel, name in zip(axes, [0, 4, 5], names):
        values = data[channel]

        if channel == 0:
            image = ax.imshow(
                values,
                origin="lower",
                aspect="auto",
                extent=extent,
                vmin=values.max().item() - 16,
                vmax=values.max().item()
            )
        else:
            image = ax.imshow(
                values,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="coolwarm",
                vmin=-1,
                vmax=1
            )

        ax.set_title(name)
        ax.set_ylabel("Hz")
        fig.colorbar(image, ax=ax)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def noise_experiment(single, mics, output_dir):
    snrs = [-30, -20, -10, 0, 10, 20, 40]

    generator = torch.Generator().manual_seed(42)

    errors = []
    coverages = []

    for snr in snrs:
        clean = single.expand(5, -1, -1)

        noise = torch.randn(
            clean.shape, generator=generator
        )

        active = slice(int(0.2 * SR), int(0.8 * SR))

        signal_power = clean[..., active].square().mean(
            dim=(1, 2), keepdim=True
        )

        noise_power = noise[..., active].square().mean(
            dim=(1, 2), keepdim=True
        )

        noise = noise * (
            signal_power / (
                noise_power * 10 ** (snr / 10)
            )
        ).sqrt()

        features = run_pipeline(clean + noise, mics)

        _, error, coverage = measure_direction(
            features, 750, 35
        )

        errors.append(error)
        coverages.append(coverage)

        print(
            f"SNR {snr:>3} dB: "
            f"MAE={error:.2f} deg, "
            f"coverage={coverage:.1f}%"
        )

    fig, axes = plt.subplots(
        2, 1, figsize=(7, 6), sharex=True
    )

    axes[0].plot(snrs, errors, "o-")
    axes[0].set_ylabel("Angular MAE (deg)")

    axes[1].plot(snrs, coverages, "o-")
    axes[1].set_ylabel("Valid frames (%)")
    axes[1].set_xlabel("Input SNR (dB)")
    axes[1].set_ylim(0, 105)

    for ax in axes:
        ax.grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "noise.png", dpi=130)
    plt.close(fig)


def frequency_experiment(mics, output_dir):
    frequencies = [
        93.75, 187.5, 375, 750,
        1500, 2250, 3000, 4500,
        6000, 7500, 9000, 9750
    ]

    converter = FoaConverter()

    cutoff = min(
        9000,
        converter.recommended_spatial_cutoff(mics)
    )

    audio = torch.cat([
        make_source(mics, f, 35)
        for f in frequencies
    ])

    foa = converter.convert(audio, mics)

    original = FoaSalsa().compute(foa)

    filtered = FoaSalsa(
        spatial_max_hz=cutoff
    ).compute(foa)

    original_errors = []
    filtered_errors = []
    original_coverage = []
    filtered_coverage = []

    print(f"\nRecommended cutoff: {cutoff:.2f} Hz")

    for i, frequency in enumerate(frequencies):
        _, e1, c1 = measure_direction(
            original[i:i + 1], frequency, 35
        )

        _, e2, c2 = measure_direction(
            filtered[i:i + 1], frequency, 35
        )

        original_errors.append(e1)
        filtered_errors.append(e2)
        original_coverage.append(c1)
        filtered_coverage.append(c2)

        print(
            f"{frequency:>8.2f} Hz: "
            f"original MAE={e1:.2f}, "
            f"coverage={c1:.1f}% | "
            f"filtered MAE={e2:.2f}, "
            f"coverage={c2:.1f}%"
        )

    fig, axes = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True
    )

    axes[0].plot(
        frequencies, original_errors,
        "o-", label="Default SALSA"
    )

    axes[0].plot(
        frequencies, filtered_errors,
        "x--", label="Array-specific cutoff"
    )

    axes[0].set_ylabel("Angular MAE (deg)")

    axes[1].plot(
        frequencies, original_coverage, "o-"
    )

    axes[1].plot(
        frequencies, filtered_coverage, "x--"
    )

    axes[1].set_ylabel("Valid frames (%)")
    axes[1].set_xlabel("Frequency (Hz)")

    for ax in axes:
        ax.axvline(
            cutoff, linestyle=":", color="gray"
        )
        ax.grid(True)

    axes[0].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "frequency.png", dpi=130)
    plt.close(fig)


def coherence_experiment(output_dir):
    generator = torch.Generator().manual_seed(42)

    signals = torch.randn(2, SR, generator=generator)

    spectrum = torch.fft.rfft(signals)
    freq = torch.fft.rfftfreq(SR, d=1 / SR)

    band = (freq >= 500) & (freq <= 1500)

    signals = torch.fft.irfft(
        spectrum * band, n=SR
    )

    signals = signals / (
        signals.square().mean(-1, keepdim=True).sqrt()
    )

    signals[:, :int(0.15 * SR)] = 0

    s1, s2 = signals
    zero = torch.zeros_like(s1)

    # Ideal FOA isolates SALSA from converter errors.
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

    freq = torch.fft.rfftfreq(N_FFT, d=1 / SR)
    band = (freq >= 500) & (freq <= 1500)

    rates = []
    names = ["Single source", "Independent overlap"]

    for i, name in enumerate(names):
        mag = magnitude[i, band, 30:60]
        coh = coherence[i, band, 30:60]

        total = mag.sum().item()
        passed = (mag & coh).sum().item()

        rate = 100 * passed / max(total, 1)
        rates.append(rate)

        print(
            f"{name}: {passed}/{total} bins, "
            f"coherence pass rate={rate:.1f}%"
        )

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(names, rates)
    ax.bar_label(bars, fmt="%.1f%%")

    ax.set_ylabel("Coherence pass rate (%)")
    ax.set_ylim(0, 110)

    fig.tight_layout()
    fig.savefig(output_dir / "coherence.png", dpi=130)
    plt.close(fig)


def main(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    mics = make_array()

    single = make_source(mics, 750, 35)
    features = run_pipeline(single, mics)

    print(
        "Single source:",
        measure_direction(features, 750, 35)
    )

    plot_features(
        features,
        "750 Hz, 35 degrees",
        output_dir / "single.png"
    )

    two = single + make_source(mics, 1500, -65)
    features = run_pipeline(two, mics)

    print(
        "Two sources, 750 Hz:",
        measure_direction(features, 750, 35)
    )

    print(
        "Two sources, 1500 Hz:",
        measure_direction(features, 1500, -65)
    )

    plot_features(
        features,
        "750 Hz at 35 deg; 1500 Hz at -65 deg",
        output_dir / "two_sources.png"
    )

    overlap = (
        make_source(mics, 750, 0)
        + make_source(mics, 750, 90)
    )

    features = run_pipeline(overlap, mics)

    angle, _, coverage = measure_direction(
        features, 750
    )

    print(
        f"Coherent overlap: angle={angle:.2f}, "
        f"coverage={coverage:.1f}%"
    )

    plot_features(
        features,
        "Coherent 750 Hz sources at 0 and 90 deg",
        output_dir / "overlap.png"
    )

    noise_experiment(single, mics, output_dir)
    frequency_experiment(mics, output_dir)
    coherence_experiment(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    main(args.output_dir)
