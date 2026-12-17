import math

import torch
import torch.nn.functional as F


class FoaConverter:
    def __init__(
        self,
        sample_rate=24000,
        n_fft=512,
        hop_length=128,
        speed_of_sound=343.0,
        regularization=1e-4
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.speed_of_sound = speed_of_sound
        self.regularization = regularization

    def recommended_spatial_cutoff(self, mics):
        if mics.ndim != 2 or mics.shape[1] != 3:
            raise ValueError("Expected microphone positions [C, 3]")

        if mics.shape[0] < 2:
            raise ValueError("At least two microphones required")

        if not torch.isfinite(mics).all():
            raise ValueError("Microphone positions must be finite")

        distances = torch.pdist(mics.to(torch.float64))
        max_distance = distances.max().item()

        if max_distance <= 1e-9:
            raise ValueError("Microphones must not all coincide")

        return min(
            self.speed_of_sound / (2 * max_distance),
            self.sample_rate / 2
        )

    def _encoding_matrix(self, mics):
        azimuth = torch.arange(
            72, device=mics.device, dtype=mics.dtype
        ) * (2 * math.pi / 72)

        z = (
            torch.arange(
                24, device=mics.device, dtype=mics.dtype
            ) + 0.5
        ) * (2 / 24) - 1

        z, azimuth = torch.meshgrid(
            z, azimuth, indexing="ij"
        )

        xy = (1 - z.square()).sqrt()

        directions = torch.stack([
            xy * azimuth.cos(),
            xy * azimuth.sin(),
            z
        ], dim=-1).reshape(-1, 3)

        _, s, vh = torch.linalg.svd(
            mics, full_matrices=False
        )

        if s[0] <= 1e-9:
            raise ValueError("Microphones must not all coincide")

        basis = vh[s > s[0] * 1e-6]
        projection = basis.T @ basis

        observable = directions @ projection

        # ACN/SN3D: W, Y, Z, X
        target = torch.cat([
            torch.ones_like(observable[:, :1]),
            observable[:, [1, 2, 0]]
        ], dim=1).T

        freq = torch.fft.rfftfreq(
            self.n_fft,
            d=1 / self.sample_rate,
            device=mics.device,
            dtype=mics.dtype
        )

        phase = (
            2 * math.pi / self.speed_of_sound
            * freq[:, None, None]
            * (mics @ directions.T)[None]
        )

        steering = torch.exp(1j * phase)

        count = directions.shape[0]

        gram = steering @ steering.mH / count

        cross = (
            target.to(steering.dtype)
            @ steering.mH
            / count
        )

        eye = torch.eye(
            mics.shape[0],
            device=mics.device,
            dtype=steering.dtype
        )

        encoder = torch.linalg.solve(
            gram + self.regularization * eye,
            cross.mH
        ).mH

        return encoder

    def convert(
        self,
        audio: torch.Tensor,
        mics: torch.Tensor
    ) -> torch.Tensor:
        """Convert MIC audio [N, C, T] to FOA [N, 4, T]."""

        if (
            audio.ndim != 3
            or not all(audio.shape)
            or audio.shape[1] < 2
        ):
            raise ValueError("Expected audio [N, C, T], C >= 2")

        if mics.shape != (audio.shape[1], 3):
            raise ValueError("Expected microphone positions [C, 3]")

        if audio.dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected float32 or float64 audio")

        if not torch.isfinite(audio).all():
            raise ValueError("Audio must be finite")

        if not torch.isfinite(mics).all():
            raise ValueError("Microphone positions must be finite")

        n, c, t = audio.shape

        mics = mics.to(
            device=audio.device,
            dtype=audio.dtype
        )

        mics = mics - mics.mean(dim=0)

        encoder = self._encoding_matrix(mics)

        window = torch.hann_window(
            self.n_fft,
            device=audio.device,
            dtype=audio.dtype
        )

        x = torch.stft(
            audio.reshape(n * c, t),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            center=True,
            pad_mode="constant",
            return_complex=True
        )

        x = x.reshape(
            n, c, self.n_fft // 2 + 1, -1
        )

        b = torch.einsum(
            "fkc,ncft->nkft",
            encoder,
            x
        )

        foa = torch.istft(
            b.reshape(n * 4, b.shape[-2], b.shape[-1]),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            center=True,
            length=t
        )

        return foa.reshape(n, 4, t)


class FoaSalsa:
    def __init__(
        self,
        sample_rate=24000,
        n_fft=512,
        hop_length=300,
        magnitude_threshold=1.5,
        spatial_max_hz=9000
    ):
        if magnitude_threshold is not None:
            if (
                not math.isfinite(magnitude_threshold)
                or magnitude_threshold <= 0
            ):
                raise ValueError("Invalid magnitude threshold")

        if not math.isfinite(spatial_max_hz) or spatial_max_hz <= 0:
            raise ValueError("Invalid spatial cutoff")

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.magnitude_threshold = magnitude_threshold
        self.spatial_max_hz = spatial_max_hz
        self.eps = 1e-10

    def _stft(self, foa):
        n, c, t = foa.shape

        window = torch.hann_window(
            self.n_fft,
            device=foa.device,
            dtype=foa.dtype
        )

        x = torch.stft(
            foa.reshape(n * c, t),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            center=True,
            pad_mode="constant",
            return_complex=True
        )

        return x.reshape(
            n, c, x.shape[-2], x.shape[-1]
        )

    def _log_spectrogram(self, x):
        return x.abs().square().clamp_min(self.eps).log()

    def _covariance(self, x):
        padded = F.pad(x, (3, 3))
        frames = padded.unfold(-1, 7, 1)

        r = torch.einsum(
            "ncftk,ndftk->nftcd",
            frames,
            frames.conj()
        )

        counts = F.pad(
            torch.ones_like(x.real[0, 0, 0]),
            (3, 3)
        )

        counts = counts.unfold(-1, 7, 1).sum(-1)

        return r / counts[None, None, :, None, None]

    def _magnitude_mask(self, x):
        mag = x[:, 0].abs()

        if self.magnitude_threshold is None:
            return torch.ones_like(mag, dtype=torch.bool)

        rms = F.pad(
            mag.square(), (1, 1), mode="replicate"
        )

        rms = rms.unfold(-1, 3, 1).mean(-1).sqrt()

        noise = mag[..., :5].mean(-1).clamp_min(self.eps)
        masks = []

        for i in range(mag.shape[-1]):
            masks.append(
                rms[..., i] > self.magnitude_threshold * noise
            )

            current = mag[..., i]

            noise = torch.where(
                current > noise,
                noise * 1.01,
                torch.where(
                    current < noise, noise * 0.99, noise
                )
            )

            noise = noise.clamp_min(self.eps)

        return torch.stack(masks, dim=-1)

    def compute(self, foa: torch.Tensor) -> torch.Tensor:
        """Compute SALSA features [N, 7, F, T]."""

        if (
            foa.ndim != 3
            or foa.shape[1] != 4
            or foa.numel() == 0
        ):
            raise ValueError("Expected non-empty FOA [N, 4, T]")

        if foa.dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected float32 or float64 audio")

        if not torch.isfinite(foa).all():
            raise ValueError("FOA audio must be finite")

        x = self._stft(foa)
        log_spec = self._log_spectrogram(x)

        r = self._covariance(x)

        values, vectors = torch.linalg.eigh(r)
        u = vectors[..., -1]

        w = u[..., :1]

        safe_w = torch.where(
            w.abs() > self.eps,
            w,
            torch.ones_like(w)
        )

        eiv = (u[..., [3, 1, 2]] / safe_w).real

        norm = torch.linalg.vector_norm(
            eiv, dim=-1, keepdim=True
        )

        eiv = eiv / norm.clamp_min(self.eps)

        coherent = (
            values[..., -1]
            > 5 * values[..., -2].clamp_min(self.eps)
        )

        freq = torch.fft.rfftfreq(
            self.n_fft,
            d=1 / self.sample_rate,
            device=x.device
        )

        band = (
            (freq >= 50)
            & (freq <= self.spatial_max_hz)
        )

        valid = (
            self._magnitude_mask(x)
            & coherent
            & band[None, :, None]
            & (w[..., 0].abs() > self.eps)
            & (norm[..., 0] > self.eps)
        )

        eiv = torch.where(valid[..., None], eiv, 0.0)

        return torch.cat(
            (log_spec, eiv.permute(0, 3, 1, 2)),
            dim=1
        )
