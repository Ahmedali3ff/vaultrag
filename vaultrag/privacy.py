"""Privacy transforms for the stored vectors.

Threat model (stated plainly in the writeup): an attacker obtains the ChromaDB
directory, plus the public embedding model, but never our key and never an
aligned (plaintext, stored-vector) pair from our corpus. Under that model the
protection is an obfuscation layer, not cryptography, and this module exists to
measure exactly where it holds and where it breaks.

Design note that makes the experiment clean: a random orthogonal rotation is
*utility-neutral* under cosine distance, because it preserves every dot product.
So any utility loss we report comes from noise or quantization, never from the
rotation itself, and the rotation's entire effect is on the attacker.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict

import numpy as np


def orthogonal_matrix(dim: int, seed: str | bytes) -> np.ndarray:
    """Deterministic orthogonal matrix from a passphrase (QR of a Gaussian draw)."""
    if isinstance(seed, str):
        seed = seed.encode("utf-8")
    digest = hashlib.sha256(seed).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    a = rng.standard_normal((dim, dim)).astype(np.float32)
    q, r = np.linalg.qr(a)
    # sign-correct so the result is a proper rotation, not a reflection
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return (q * d).astype(np.float32)


def rotate(vectors: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (vectors @ R.T).astype(np.float32)


def add_noise(vectors: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Gaussian noise on the unit sphere, re-normalised.

    sigma is expressed as a fraction of the vector norm, so 0.1 means the noise
    has a tenth of the signal's magnitude. Applied after L2 normalisation.
    """
    if sigma <= 0:
        return vectors.astype(np.float32)
    rng = np.random.default_rng(seed)
    v = _normalize(vectors)
    noise = rng.standard_normal(v.shape).astype(np.float32) * sigma
    return _normalize(v + noise)


def quantize_int8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-vector symmetric int8 quantization. Returns (codes, scales)."""
    v = _normalize(vectors)
    scale = np.abs(v).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1e-8
    codes = np.clip(np.round(v / scale), -127, 127).astype(np.int8)
    return codes, scale.astype(np.float32)


def dequantize_int8(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (codes.astype(np.float32) * scales).astype(np.float32)


def quantize_binary(vectors: np.ndarray) -> np.ndarray:
    """Sign-bit quantization: 1 bit per dimension, 32x smaller than float32."""
    return np.packbits(_normalize(vectors) > 0, axis=1)


def dequantize_binary(bits: np.ndarray, dim: int) -> np.ndarray:
    sign = np.unpackbits(bits, axis=1)[:, :dim].astype(np.float32) * 2 - 1
    return sign.astype(np.float32)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1e-8
    return (v / n).astype(np.float32)


@dataclass
class ProtectionConfig:
    """One point on the privacy/utility frontier."""

    name: str
    rotate: bool = False
    sigma: float = 0.0
    quant: str = "none"   # none | int8 | binary

    def to_dict(self) -> Dict:
        return {"name": self.name, "rotate": self.rotate, "sigma": self.sigma, "quant": self.quant}


CONFIGS = [
    ProtectionConfig("plain"),
    ProtectionConfig("plain_int8", quant="int8"),
    ProtectionConfig("plain_binary", quant="binary"),
    ProtectionConfig("rotated", rotate=True),
    ProtectionConfig("rot_noise_0.005", rotate=True, sigma=0.005),
    ProtectionConfig("rot_noise_0.01", rotate=True, sigma=0.01),
    ProtectionConfig("rot_noise_0.02", rotate=True, sigma=0.02),
    ProtectionConfig("rot_noise_0.05", rotate=True, sigma=0.05),
    ProtectionConfig("rot_int8", rotate=True, quant="int8"),
    ProtectionConfig("rot_binary", rotate=True, quant="binary"),
]


def protect(vectors: np.ndarray, cfg: ProtectionConfig, key: str, seed: int = 0) -> np.ndarray:
    """Apply a config to corpus vectors. Returns float32 vectors to store."""
    v = vectors.astype(np.float32)
    if cfg.rotate:
        v = rotate(v, orthogonal_matrix(v.shape[1], key))
    if cfg.sigma > 0:
        v = add_noise(v, cfg.sigma, seed=seed)
    if cfg.quant == "int8":
        codes, scales = quantize_int8(v)
        v = dequantize_int8(codes, scales)
    elif cfg.quant == "binary":
        bits = quantize_binary(v)
        v = dequantize_binary(bits, v.shape[1])
    return v


def protect_query(qvecs: np.ndarray, cfg: ProtectionConfig, key: str) -> np.ndarray:
    """The query must be transformed with the same key, which is why the
    hardened mode needs a key-holding service rather than a bare database file."""
    v = qvecs.astype(np.float32)
    if cfg.rotate:
        v = rotate(v, orthogonal_matrix(v.shape[1], key))
    return v
