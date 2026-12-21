import numpy as np
import pytest

from vaultrag.privacy import (CONFIGS, ProtectionConfig, add_noise, dequantize_int8, orthogonal_matrix,
                              protect, protect_query, quantize_binary, quantize_int8, rotate)


def _unit(n=32, d=64, seed=0):
    v = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_rotation_is_an_isometry():
    v = _unit()
    R = orthogonal_matrix(v.shape[1], "key")
    r = rotate(v, R)
    before = v @ v.T
    after = r @ r.T
    assert np.allclose(before, after, atol=1e-4)


def test_rotation_is_deterministic_but_key_dependent():
    v = _unit(4)
    a = rotate(v, orthogonal_matrix(v.shape[1], "key-a"))
    b = rotate(v, orthogonal_matrix(v.shape[1], "key-a"))
    c = rotate(v, orthogonal_matrix(v.shape[1], "key-b"))
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_int8_round_trip_is_close():
    v = _unit()
    codes, scales = quantize_int8(v)
    back = dequantize_int8(codes, scales)
    cos = np.sum(back * v, axis=1) / (np.linalg.norm(back, axis=1) * np.linalg.norm(v, axis=1))
    assert cos.min() > 0.99


def test_binary_quantization_is_32x_smaller():
    v = _unit(8, 256)
    bits = quantize_binary(v)
    assert bits.shape == (8, 32)


def test_noise_of_zero_changes_nothing():
    v = _unit()
    assert np.allclose(add_noise(v, 0.0), v, atol=1e-6)


def test_noise_preserves_unit_norm():
    v = _unit()
    n = add_noise(v, 0.1)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-4)


def test_protect_is_deterministic_and_query_matches_corpus():
    v = _unit(4)
    cfg = ProtectionConfig("rot", rotate=True)
    a = protect(v, cfg, "k", seed=0)
    b = protect(v, cfg, "k", seed=0)
    assert np.allclose(a, b)
    # a query vector protected the same way lands in the same space
    q = protect_query(v[:1], cfg, "k")
    assert np.allclose(q, a[:1], atol=1e-5)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_every_config_preserves_shape(cfg):
    v = _unit(6)
    out = protect(v, cfg, "k", seed=0)
    assert out.shape == v.shape and np.isfinite(out).all()
