"""List / extract selected members of a remote ZIP via HTTP Range requests.

Lets us inspect SmartDoc-QA (13.7 GB) and B-MOD (5.5 GB) and pull only the
files we need while the full download is still running.

Usage:
  python3 -I remote_zip.py list    URL  [--out listing.tsv]
  python3 -I remote_zip.py extract URL  OUT_DIR  PATTERN [PATTERN ...]
     (PATTERN = fnmatch glob on the member name, e.g. '*.txt' '*/D01/*')
"""
import argparse
import fnmatch
import io
import os
import sys
import urllib.request
import zipfile


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block = url, 0, block
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])
        self._cache = {}  # block_index -> bytes (tiny LRU-free cache)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, start, end):  # inclusive end
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(f"retry {attempt+1}: {e}", file=sys.stderr)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n <= self.block:  # small reads (headers): go through block cache
            out = bytearray()
            while len(out) < n:
                bi = (self.pos + len(out)) // self.block
                if bi not in self._cache:
                    if len(self._cache) > 64:
                        self._cache.clear()
                    s = bi * self.block
                    self._cache[bi] = self._fetch(s, min(s + self.block, self.size) - 1)
                blk = self._cache[bi]
                off = (self.pos + len(out)) - bi * self.block
                out += blk[off: off + n - len(out)]
            data = bytes(out)
        else:
            data = self._fetch(self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "extract"])
    ap.add_argument("url")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    zf = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(a.url), buffer_size=1 << 16))
    if a.cmd == "list":
        lines = [f"{i.filename}\t{i.file_size}\t{i.compress_size}" for i in zf.infolist()]
        if a.out:
            with open(a.out, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(f"{len(lines)} members -> {a.out}")
        else:
            print("\n".join(lines))
        return
    out_dir, pats = a.rest[0], a.rest[1:]
    root = os.path.realpath(out_dir)
    sel = [i for i in zf.infolist() if not i.is_dir() and any(fnmatch.fnmatch(i.filename, p) for p in pats)]
    print(f"extracting {len(sel)} members, {sum(i.compress_size for i in sel)/1e6:.1f} MB compressed")
    for i in sel:
        dest = os.path.realpath(os.path.join(out_dir, i.filename))
        if not dest.startswith(root + os.sep):  # zip-slip guard
            print("skip unsafe path", i.filename)
            continue
        if os.path.exists(dest) and os.path.getsize(dest) == i.file_size:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with zf.open(i) as src, open(dest, "wb") as dst:
            dst.write(src.read())
    print("done")


if __name__ == "__main__":
    main()
