"""
Configure TLS before importing torch/torchvision/urllib (avoids CERTIFICATE_VERIFY_FAILED on macOS, etc.).
Import this module first in inference.py and model_arch.py.
"""
from __future__ import annotations

import os
import ssl

_INITIALIZED = False


def init() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True

    if os.environ.get("SSL_UNVERIFIED_DEV") == "1":
        ssl._create_default_https_context = ssl._create_unverified_context
        return

    try:
        import certifi

        ca = certifi.where()
    except ImportError:
        ca = None

    if ca:
        os.environ["SSL_CERT_FILE"] = ca
        os.environ["REQUESTS_CA_BUNDLE"] = ca
        os.environ["CURL_CA_BUNDLE"] = ca

        def _https_context(*_a, **_kw):
            return ssl.create_default_context(cafile=ca)

        ssl._create_default_https_context = _https_context


init()
