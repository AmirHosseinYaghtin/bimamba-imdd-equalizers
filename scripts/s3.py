"""Minimal S3 client for CI jobs (the university's SeaweedFS storage). Uses boto3 when it is
installed, otherwise the standard-library client in scripts/s3_lite.py (same commands), so jobs
still reach S3 when PyPI is unreachable from the cluster.

    python scripts/s3.py ls  [prefix]                 list objects
    python scripts/s3.py get <prefix> <local_dir>     download every object under <prefix>
    python scripts/s3.py put <local_dir> <prefix>     upload a folder (recursively)

Settings come from environment variables (set them as GitLab CI/CD variables):
    S3_ENDPOINT            e.g. https://s3.example.org
    S3_BUCKET              your bucket name
    AWS_ACCESS_KEY_ID      access key      (mark "Masked" in GitLab)
    AWS_SECRET_ACCESS_KEY  secret key      (mark "Masked" in GitLab)
On your own computer use rclone instead (same storage, same keys).
"""
import os, sys
from pathlib import Path

try:
    import boto3
    from botocore.config import Config
except ImportError:                                  # PyPI unreachable: fall back to the stdlib client
    boto3 = None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from s3_lite import S3Lite


class _Boto:
    def __init__(self):
        self.s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"],
                               config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}))
        self.bucket = os.environ["S3_BUCKET"]

    def keys(self, prefix):
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            for o in page.get("Contents", []):
                yield o["Key"], o["Size"]

    def download(self, key, path):
        self.s3.download_file(self.bucket, key, str(path))

    def upload(self, path, key):
        self.s3.upload_file(str(path), self.bucket, key)


def client():
    return _Boto() if boto3 is not None else S3Lite()


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    s3 = client()
    bucket = os.environ["S3_BUCKET"]
    if boto3 is None:
        print("(boto3 not installed: using the built-in S3 client)", flush=True)
    if cmd == "ls":
        for k, size in s3.keys(args[0] if args else ""):
            print(f"{size:>12,}  {k}")
    elif cmd == "get":
        prefix, dst = args[0].rstrip("/") + "/", Path(args[1])
        n = 0
        for k, size in list(s3.keys(prefix)):
            out = dst / k[len(prefix):]
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download(k, out); n += 1
            print(f"get {k} ({size / 1e6:.1f} MB)", flush=True)
        if n == 0:
            sys.exit(f"nothing found under s3://{bucket}/{prefix}")
    elif cmd == "put":
        src, prefix = Path(args[0]), args[1].rstrip("/")
        for f in sorted(p for p in src.rglob("*") if p.is_file()):
            k = f"{prefix}/{f.relative_to(src).as_posix()}"
            s3.upload(f, k)
            print(f"put {k}", flush=True)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
