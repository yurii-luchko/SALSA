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
    foa = FoaConverter(sample_rate=SR).convert(audio, mics)

    salsa = FoaSalsa(
        sample_rate=SR,
        n_fft=N_FFT,
        hop_length=HOP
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


def main(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    mics = make_array()

    # Example 1: single source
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

    # Example 2: two different frequencies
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

    # Example 3: coherent sources at the same frequency
    overlap = (
        make_source(mics, 750, 0)
        + make_source(mics, 750, 90)
    )

    features = run_pipeline(overlap, mics)

    angle, _, coverage = measure_direction(features, 750)

    print(
        f"Coherent overlap: angle={angle:.2f}, "
        f"coverage={coverage:.1f}%"
    )

    plot_features(
        features,
        "Coherent 750 Hz sources at 0 and 90 deg",
        output_dir / "overlap.png"
    )

    # Example 4: noise robustness
    snrs = [-30, -20, -10, 0, 10, 20, 40]

    generator = torch.Generator().manual_seed(42)

    errors = []
    coverages = []

    for snr in snrs:
        clean = single.expand(5, -1, -1)

        noise = torch.randn(
            clean.shape,
            generator=generator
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    main(args.output_dir)
