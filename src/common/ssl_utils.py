# -*- coding: utf-8 -*-
"""
Shared SSL context helper for stdlib urllib HTTPS requests.

macOS Python installers (notably python.org frameworks) ship OpenSSL without
linking the macOS System Keychain, causing ``CERTIFICATE_VERIFY_FAILED``
(``_ssl.c:1006``) on stdlib ``urllib.request.urlopen`` calls even when ``pip``
and ``requests``/``httpx`` succeed via bundled ``certifi``.
"""
import os
import ssl
from pathlib import Path


def get_ssl_context() -> ssl.SSLContext:
    """Return an SSLContext backed by an explicit CA bundle or ``certifi``.

    Resolution order:
    1. Explicit environment override (``SSL_CERT_FILE``, ``REQUESTS_CA_BUNDLE``,
       ``CURL_CA_BUNDLE``) if it points to an existing file, or ``SSL_CERT_DIR``
       if it points to an existing directory.
    2. ``certifi.where()`` CA bundle when ``certifi`` is installed.
    3. System default OpenSSL trust store fallback.
    """
    for env_var in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE'):
        ca_path = (os.environ.get(env_var) or '').strip()
        if ca_path and Path(ca_path).is_file():
            return ssl.create_default_context(cafile=ca_path)

    ca_dir = (os.environ.get('SSL_CERT_DIR') or '').strip()
    if ca_dir and Path(ca_dir).is_dir():
        return ssl.create_default_context(capath=ca_dir)

    try:
        import certifi
        ca_bundle = certifi.where()
        if ca_bundle and Path(ca_bundle).is_file():
            return ssl.create_default_context(cafile=ca_bundle)
    except Exception:
        pass

    return ssl.create_default_context()
