"""The egress instrument must catch a real call and stay quiet on a local one."""
import numpy as np

from vaultrag import audit as vaudit


def test_positive_control_is_detected():
    report = vaudit.positive_control("https://example.com")
    assert report["external_connections"] >= 1
    assert report["clean"] is False
    assert any(e["event"].startswith("socket.") for e in report["events"])


def test_a_local_computation_records_nothing():
    audit = vaudit.EgressAudit().install()
    a = np.random.default_rng(0).standard_normal((64, 64))
    _ = a @ a.T
    report = audit.report("local")
    assert report["external_connections"] == 0
    assert report["clean"] is True


def test_localhost_is_not_counted_as_egress():
    audit = vaudit.EgressAudit().install()
    assert vaudit._is_local("127.0.0.1:8765")
    assert vaudit._is_local("localhost:80")
    assert not vaudit._is_local("93.184.216.34:443")
