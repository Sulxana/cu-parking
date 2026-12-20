"""Make a self-signed HTTPS certificate so a phone on the same Wi-Fi can use its camera.

Browsers only allow the camera on HTTPS (or localhost). Run once:
    .venv/Scripts/python backend/make_cert.py
It writes certs/cert.pem and certs/key.pem for localhost and this
computer's current network addresses. The phone shows a warning the
first time ("not private"): choose Advanced -> Proceed.
"""
import datetime
import ipaddress
import os
import socket

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

OUT = os.path.join(os.path.dirname(__file__), "..", "certs")


def local_ips():
    ips = {"127.0.0.1"}
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))          # no packet is sent; picks the LAN interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(ips)


def main():
    os.makedirs(OUT, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "CU Parking (local)")])
    ips = local_ips()
    alt = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=60))
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .sign(key, hashes.SHA256()))
    open(os.path.join(OUT, "key.pem"), "wb").write(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()))
    open(os.path.join(OUT, "cert.pem"), "wb").write(cert.public_bytes(serialization.Encoding.PEM))
    print("Certificate for:", ", ".join(["localhost"] + ips))
    for ip in ips:
        if ip != "127.0.0.1":
            print(f"On the phone open:  https://{ip}:5443")


if __name__ == "__main__":
    main()
