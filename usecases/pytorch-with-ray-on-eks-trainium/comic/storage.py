"""One storage code path for Ray Train checkpoints and Ray Serve model loading.

Ray Train writes checkpoints through a pyarrow filesystem, and Ray Serve reads them back through
one. On EKS or HyperPod the default S3 filesystem picks up the pod's IAM role (IRSA / EKS Pod
Identity). ``AWS_ENDPOINT_URL[_S3]``, if set, points pyarrow at another S3-compatible endpoint.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple
from urllib.parse import urlparse


def endpoint() -> Optional[str]:
    """The S3 endpoint override, if any (``AWS_ENDPOINT_URL_S3`` or ``AWS_ENDPOINT_URL``)."""
    return os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")


def s3_filesystem():
    """A pyarrow S3 filesystem: real S3 via the default credential chain, or the endpoint override."""
    import pyarrow.fs as pafs

    url = endpoint()
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-2"
    if not url:
        return pafs.S3FileSystem(region=region)  # IAM role / default credential chain
    u = urlparse(url)
    return pafs.S3FileSystem(
        endpoint_override=u.netloc, scheme=u.scheme or "http", region=region,
        access_key=os.environ.get("AWS_ACCESS_KEY_ID"),
        secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        allow_bucket_creation=True,
    )


def split(uri: str) -> Tuple[Optional[object], str]:
    """``s3://bucket/key`` -> (filesystem, ``bucket/key``); a local path -> (None, path).

    Pass the pair to ``RunConfig(storage_path=..., storage_filesystem=...)`` or
    ``Checkpoint(path, filesystem=...)``.
    """
    if uri.startswith("s3://"):
        return s3_filesystem(), uri[len("s3://"):]
    return None, uri
