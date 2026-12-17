import math

import torch

from foasalsa import FoaSalsa, FoaConverter


def make_foa(frequency, azimuth, onset=0.15):
    t = torch.arange(24000) / 24000

    s = torch.sin(2 * math.pi * frequency * t)
    s = s * (t >= onset)

    a = math.radians(azimuth)

    return torch.stack([
        s,
        s * math.sin(a),
        torch.zeros_like(s),
        s * math.cos(a)
    ]).unsqueeze(0)


def planar_array():
    return torch.tensor([
        [-0.025, -0.025, 0.0],
        [-0.025,  0.025, 0.0],
        [ 0.025, -0.025, 0.0],
        [ 0.025,  0.025, 0.0]
    ])


def make_mic_audio(mics, frequency, azimuth, elevation=0):
    a = math.radians(azimuth)
    e = math.radians(elevation)

    direction = mics.new_tensor([
        math.cos(e) * math.cos(a),
        math.cos(e) * math.sin(a),
        math.sin(e)
    ])

    t = torch.arange(24000, dtype=mics.dtype) / 24000

    arrival = (
        t[None, :]
        + (mics @ direction)[:, None] / 343
    )

    signal = torch.sin(
        2 * math.pi * frequency * arrival
    )

    signal = signal * (arrival >= 0.15)

    return signal.unsqueeze(0)


def test_single_source():
    salsa = FoaSalsa()

    foa = make_foa(750, 35)
    features = salsa.compute(foa)

    assert features.shape == (1, 7, 257, 81)
    assert torch.isfinite(features).all()

    peak = salsa._stft(foa)[0, 0].abs().square().mean(-1)
    assert peak.argmax().item() == 16

    direction = features[0, 4:, 16, 30:60].mean(-1)

    expected = torch.tensor([
        math.cos(math.radians(35)),
        math.sin(math.radians(35)),
        0.0
    ])

    torch.testing.assert_close(
        direction, expected, atol=1e-3, rtol=0
    )


def test_two_sources():
    foa = make_foa(750, 0) + make_foa(1500, -90)

    features = FoaSalsa().compute(foa)

    d1 = features[0, 4:, 16, 30:60].mean(-1)
    d2 = features[0, 4:, 32, 30:60].mean(-1)

    torch.testing.assert_close(
        d1, torch.tensor([1., 0., 0.]),
        atol=1e-3, rtol=0
    )

    torch.testing.assert_close(
        d2, torch.tensor([0., -1., 0.]),
        atol=1e-3, rtol=0
    )


def test_silence():
    foa = torch.zeros(2, 4, 2400)

    for threshold in [1.5, None]:
        features = FoaSalsa(
            magnitude_threshold=threshold
        ).compute(foa)

        assert features.shape == (2, 7, 257, 9)
        assert torch.isfinite(features).all()
        assert torch.count_nonzero(features[:, 4:]) == 0


def test_converter_pipeline():
    mics = planar_array()

    audio = (
        make_mic_audio(mics, 750, 35)
        + make_mic_audio(mics, 1500, -65)
    )

    foa = FoaConverter().convert(audio, mics)

    assert foa.shape == (1, 4, 24000)
    assert torch.isfinite(foa).all()
    assert foa[:, 2].abs().max() < 1e-6

    features = FoaSalsa().compute(foa)

    for frequency, angle in [(750, 35), (1500, -65)]:
        k = round(frequency * 512 / 24000)
        v = features[0, 4:, k, 30:60].mean(-1)

        assert v.norm() > 0.95

        estimate = math.degrees(
            math.atan2(v[1].item(), v[0].item())
        )

        error = abs(
            (estimate - angle + 180) % 360 - 180
        )

        print(
            f"{frequency} Hz: "
            f"expected={angle}, "
            f"estimated={estimate:.2f}, "
            f"error={error:.2f}"
        )

        assert error < 5


def test_planar_ambiguity():
    mics = planar_array()

    above = make_mic_audio(
        mics, 750, 35, elevation=40
    )

    below = make_mic_audio(
        mics, 750, 35, elevation=-40
    )

    torch.testing.assert_close(above, below)


def test_continuous_signal():
    foa = make_foa(750, 35, onset=0)

    features = FoaSalsa(
        magnitude_threshold=None
    ).compute(foa)

    vectors = features[0, 4:, 16, 30:60]

    expected = torch.tensor([
        math.cos(math.radians(35)),
        math.sin(math.radians(35)),
        0.0
    ])

    torch.testing.assert_close(
        vectors,
        expected[:, None].expand_as(vectors),
        atol=1e-3,
        rtol=0
    )


def test_frequency_mask():
    cutoff = FoaConverter().recommended_spatial_cutoff(
        planar_array()
    )

    assert 2400 < cutoff < 2450

    foa = make_foa(750, 35) + make_foa(3000, 35)

    original = FoaSalsa().compute(foa)

    filtered = FoaSalsa(
        spatial_max_hz=cutoff
    ).compute(foa)

    freq = torch.fft.rfftfreq(512, d=1 / 24000)

    assert torch.count_nonzero(
        original[0, 4:, 64, 30:60]
    ) > 0

    torch.testing.assert_close(
        original[:, :4],
        filtered[:, :4]
    )

    torch.testing.assert_close(
        original[:, 4:, freq <= cutoff],
        filtered[:, 4:, freq <= cutoff]
    )

    assert torch.count_nonzero(
        filtered[:, 4:, freq > cutoff]
    ) == 0
