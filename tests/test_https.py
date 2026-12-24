"""The phones' HTTPS server: one phone that got stuck while connecting must not block the others."""
import http.client
import os
import socket
import ssl
import sys
import threading

import pytest

import test_app  # noqa: F401  (a temporary database, never the real one)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import app as A
import make_cert


def test_a_stuck_phone_does_not_block_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(make_cert, "OUT", str(tmp_path))
    make_cert.main()
    server = A.https_server("127.0.0.1", 0, str(tmp_path / "cert.pem"), str(tmp_path / "key.pem"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stuck = [socket.create_connection(("127.0.0.1", server.server_port)) for _ in range(5)]      # connected, then silent
    try:
        for path in ("/", "/gate", "/api/state?user_id=1&role=driver"):
            c = http.client.HTTPSConnection("127.0.0.1", server.server_port, timeout=10,
                                            context=ssl._create_unverified_context())
            c.request("GET", path)
            assert c.getresponse().status == 200
            c.close()
    finally:
        for s in stuck:
            s.close()
        server.shutdown()


# ---------------- the address follows the Wi-Fi ----------------

@pytest.fixture()
def network(tmp_path, monkeypatch):
    """A laptop whose address the test chooses."""
    now = {"ip": "10.1.1.5"}
    monkeypatch.setattr(make_cert, "OUT", str(tmp_path))
    monkeypatch.setattr(make_cert, "lan_ip", lambda: now["ip"])
    monkeypatch.setattr(make_cert, "local_ips", lambda: sorted({"127.0.0.1", now["ip"] or "127.0.0.1"}))
    monkeypatch.setitem(A.phone, "ip", None)
    return now


def test_certificate_is_made_only_for_a_new_address(network):
    assert make_cert.ensure("10.1.1.5") and not make_cert.ensure("10.1.1.5")
    network["ip"] = "10.2.2.7"
    assert make_cert.ensure("10.2.2.7")
    assert not make_cert.ensure("10.1.1.5")                    # back on the first Wi-Fi: the phone need not agree again


def test_broken_certificate_is_replaced(network, tmp_path):
    (tmp_path / "cert.pem").write_text("nonsense")
    assert make_cert.ensure("10.1.1.5") and "10.1.1.5" in make_cert.covered()


def test_hotspot_of_the_laptop_comes_first(network, monkeypatch):
    monkeypatch.setattr(make_cert, "local_ips", lambda: ["10.1.1.5", make_cert.HOTSPOT, "127.0.0.1"])
    assert make_cert.phone_ip() == make_cert.HOTSPOT


def test_another_wifi_needs_no_restart(network, tmp_path):
    pem = [str(tmp_path / n) for n in ("cert.pem", "key.pem")]
    make_cert.ensure("10.1.1.5")
    server = A.https_server("127.0.0.1", 0, *pem)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = A.app.test_client()

    def names():
        from cryptography import x509
        cert = x509.load_pem_x509_certificate(ssl.get_server_certificate(("127.0.0.1", server.server_port), timeout=10).encode())
        found = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return [str(ip) for ip in found.get_values_for_type(x509.IPAddress)]
    try:
        assert A.follow_network(server.ssl_context, *pem)
        assert client.get("/api/phone").get_json()["url"] == "https://10.1.1.5:5443" and "10.1.1.5" in names()
        assert not A.follow_network(server.ssl_context, *pem)
        network["ip"] = "10.2.2.7"
        assert A.follow_network(server.ssl_context, *pem)
        assert client.get("/api/phone").get_json()["url"] == "https://10.2.2.7:5443" and "10.2.2.7" in names()
        network["ip"] = None
        A.follow_network(server.ssl_context, *pem)
        assert client.get("/api/phone").get_json()["url"] is None
    finally:
        server.shutdown()


def test_phone_page_opens():
    assert A.app.test_client().get("/phone").status_code == 200


def test_every_toy_car_driver_has_a_code():
    """The QR page shows one code per toy car; it gives away nothing but the names."""
    got = A.app.test_client().get("/api/phone").get_json()["drivers"]
    assert [d["id"] for d in got] == [1, 2, 3] and all(set(d) == {"id", "name"} and d["name"] for d in got)
