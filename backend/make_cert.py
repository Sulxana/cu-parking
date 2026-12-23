"""Make a self-signed HTTPS certificate so a phone on the same Wi-Fi can use its camera.

Browsers only allow the camera on HTTPS (or localhost). app.py calls ensure() by itself, at the start and
whenever the laptop joins another Wi-Fi, so nothing has to be typed or run by hand. The files are
certs/cert.pem and certs/key.pem. The phone shows a warning the first time ("not private"): choose
Advanced -> Proceed.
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
HOTSPOT = "192.168.137.1"      # the laptop's own address when its Windows "Mobile hotspot" is on


def lan_ip():
    """The address on the network that leads outside (the Wi-Fi), or None without a network."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))      # no packet is sent; picks the LAN interface
            ip = s.getsockname()[0]
    except OSError:
        return None
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


def local_ips():
    ips = {"127.0.0.1"} | ({lan_ip()} - {None})
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(ips)


def phone_ip():
    """Where a phone finds this laptop now: its own hotspot if that is on, otherwise the Wi-Fi address."""
    return HOTSPOT if HOTSPOT in local_ips() else lan_ip()


def covered():
    """The addresses in the certificate we have; empty if there is none, it is broken or it ends within a week."""
    try:
        with open(os.path.join(OUT, "cert.pem"), "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())
        if not os.path.exists(os.path.join(OUT, "key.pem")):
            return []
        if cert.not_valid_after_utc < datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=7):
            return []
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return [str(ip) for ip in names.get_values_for_type(x509.IPAddress)]
    except (OSError, ValueError, x509.ExtensionNotFound):
        return []


def ensure(ip=None):
    """A certificate that covers this address; True if a new one was made. The addresses of earlier networks stay
    in it, so back on a known Wi-Fi the certificate, and the phone's permission for it, is still the same."""
    old = covered()
    if old and (ip is None or ip in old):
        return False
    main(old[-20:])
    return True


def main(more=()):
    os.makedirs(OUT, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "CU Parking (local)")])
    ips = sorted({*local_ips(), *more})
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


if __name__ == "__main__":
    main()
