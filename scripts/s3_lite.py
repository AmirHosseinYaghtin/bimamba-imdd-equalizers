"""Dependency-free S3 client (Python standard library only), used by scripts/s3.py when boto3
cannot be installed (the cluster sometimes cannot reach PyPI). Implements AWS Signature
Version 4 for the three operations the CI needs: list objects (v2), download, upload, with
path-style addressing (as the university's SeaweedFS storage expects).

Settings: S3_ENDPOINT, S3_BUCKET, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, optional S3_REGION
(default us-east-1). Self-test against AWS's published signature examples:
    python scripts/s3_lite.py --selftest
"""
import datetime, hashlib, hmac, os, shutil, sys, time, urllib.error, urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlparse

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _hmac(key, msg):
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def sign(method, host, path, query, headers, payload_hash, akid, secret, region, service, amz_date):
    """AWS SigV4. `headers` (lower-case names) must already contain x-amz-date (and, for S3,
    x-amz-content-sha256); host is added here. Returns the Authorization header value."""
    h = dict(headers, host=host)
    canon_uri = quote(path, safe="/~")
    canon_qs = "&".join(f"{quote(k, safe='~')}={quote(str(v), safe='~')}" for k, v in sorted(query.items()))
    names = sorted(h)
    canon_headers = "".join(f"{n}:{str(h[n]).strip()}\n" for n in names)
    signed = ";".join(names)
    creq = "\n".join([method, canon_uri, canon_qs, canon_headers, signed, payload_hash])
    date = amz_date[:8]
    scope = f"{date}/{region}/{service}/aws4_request"
    sts = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(creq.encode()).hexdigest()])
    k = _hmac(("AWS4" + secret).encode(), date)
    for part in (region, service, "aws4_request"):
        k = _hmac(k, part)
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    return f"AWS4-HMAC-SHA256 Credential={akid}/{scope}, SignedHeaders={signed}, Signature={sig}"


class S3Lite:
    def __init__(self):
        self.endpoint = os.environ["S3_ENDPOINT"].rstrip("/")
        self.host = urlparse(self.endpoint).netloc
        self.bucket = os.environ["S3_BUCKET"]
        self.akid, self.secret = os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"]
        self.region = os.environ.get("S3_REGION", "us-east-1")

    def _request(self, method, key="", query=None, body=None, payload_hash=EMPTY_SHA256, out=None, tries=5):
        query = query or {}
        path = f"/{self.bucket}" + (f"/{key}" if key else "")
        for attempt in range(tries):
            amz = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            headers = {"x-amz-date": amz, "x-amz-content-sha256": payload_hash}
            auth = sign(method, self.host, path, query, headers, payload_hash, self.akid, self.secret,
                        self.region, "s3", amz)
            qs = "&".join(f"{quote(k, safe='~')}={quote(str(v), safe='~')}" for k, v in sorted(query.items()))
            url = self.endpoint + quote(path, safe="/~") + (f"?{qs}" if qs else "")
            data = open(body, "rb") if isinstance(body, str) else body
            req = urllib.request.Request(url, data=data, method=method,
                                         headers=dict(headers, Authorization=auth))
            if isinstance(body, str):
                req.add_header("Content-Length", str(os.path.getsize(body)))
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    if out is not None:
                        with open(out, "wb") as f:
                            shutil.copyfileobj(r, f, 1 << 20)
                        return None
                    return r.read()
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                    raise RuntimeError(f"S3 {method} {path}: HTTP {e.code} {e.read()[:300]!r}") from None
                if attempt == tries - 1:
                    raise
                time.sleep(2 ** attempt)
            finally:
                if isinstance(body, str):
                    data.close()

    def keys(self, prefix):
        token = None
        while True:
            q = {"list-type": "2", "prefix": prefix}
            if token:
                q["continuation-token"] = token
            root = ET.fromstring(self._request("GET", query=q))
            for c in root.findall("{*}Contents"):
                yield c.find("{*}Key").text, int(c.find("{*}Size").text)
            if (root.findtext("{*}IsTruncated") or "false").lower() != "true":
                return
            token = root.findtext("{*}NextContinuationToken")

    def download(self, key, path):
        self._request("GET", key, out=path)

    def upload(self, path, key):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self._request("PUT", key, body=str(path), payload_hash=h.hexdigest())


def _selftest():
    # 1) AWS SigV4 test suite, "get-vanilla" (service "service", no payload header)
    a = sign("GET", "example.amazonaws.com", "/", {}, {"x-amz-date": "20150830T123600Z"}, EMPTY_SHA256,
             "AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "us-east-1", "service", "20150830T123600Z")
    assert a.endswith("Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"), a
    # 2) S3 developer guide example: GET /test.txt with a Range header
    b = sign("GET", "examplebucket.s3.amazonaws.com", "/test.txt", {},
             {"range": "bytes=0-9", "x-amz-content-sha256": EMPTY_SHA256, "x-amz-date": "20130524T000000Z"},
             EMPTY_SHA256, "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "us-east-1", "s3",
             "20130524T000000Z")
    assert b.endswith("Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"), b
    print("SigV4 self-test passed (2 AWS reference signatures)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
