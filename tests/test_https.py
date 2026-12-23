"""The phones' HTTPS server: one phone that got stuck while connecting must not block the others."""
import http.client
import os
import socket
import ssl
import sys
import threading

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
