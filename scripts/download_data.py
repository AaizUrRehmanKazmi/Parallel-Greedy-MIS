#!/usr/bin/env python3
"""
Download the SNAP graphs of the proposal (section 5.2) into data/ (not committed to git).

    python3 scripts/download_data.py                      # web-Google, roadNet-CA, com-LiveJournal
    python3 scripts/download_data.py --all                # + com-Orkut (about 1.7 GB of text)
    python3 scripts/download_data.py web-Google           # only the named datasets
    python3 scripts/download_data.py --list               # show datasets, URLs, expected sizes
    python3 scripts/download_data.py --convert            # also build data/*.csr with ./convert

Works on Linux, macOS and Windows (only needs Python 3, no curl/wget/gunzip). For each dataset it:
  1. downloads <name>.txt.gz to data/ (resumes nothing, but writes to .part so a failed download is never mistaken
     for a finished one) and retries 3 times,
  2. decompresses it to data/<file>.txt (streaming, so big files do not need RAM),
  3. verifies it against the '# Nodes: N Edges: M' header SNAP puts in every file: node count from the header and
     the number of data lines must equal the edge count,
  4. optionally runs ./convert to produce the validated binary cache data/<file>.csr.
Already-downloaded files are skipped unless --force is given. If snap.stanford.edu is blocked or a link has moved,
download the .txt.gz by hand from https://snap.stanford.edu/data/ and put it in data/, or use --mirror <base-url>.
"""
import argparse
import gzip
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name -> (url path under the mirror base, text file name, nodes, edges as listed in the SNAP header)
DATASETS = {
    "web-Google": ("web-Google.txt.gz", "web-Google.txt", 875713, 5105039),
    "roadNet-CA": ("roadNet-CA.txt.gz", "roadNet-CA.txt", 1965206, 2766607),
    "com-lj":     ("bigdata/communities/com-lj.ungraph.txt.gz", "com-lj.ungraph.txt", 3997962, 34681189),
    "com-orkut":  ("bigdata/communities/com-orkut.ungraph.txt.gz", "com-orkut.ungraph.txt", 3072441, 117185083),
}
DEFAULT = ["web-Google", "roadNet-CA", "com-lj"]
BASE = "https://snap.stanford.edu/data/"


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}"
        n /= 1024


def download(url, dest, retries=3):
    part = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mis-project)"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, 0.0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 0.5:
                        pct = f" ({100 * done / total:.0f}%)" if total else ""
                        print(f"\r  downloading {human(done)}{pct}   ", end="", flush=True)
                        last = time.time()
            print(f"\r  downloaded {human(done)}                    ")
            os.replace(part, dest)
            return True
        except Exception as e:  # network errors, HTTP errors, timeouts
            print(f"\n  attempt {attempt}/{retries} failed: {e}")
            if os.path.exists(part):
                os.remove(part)
            time.sleep(2 * attempt)
    return False


def gunzip(src, dest):
    part = dest + ".part"
    with gzip.open(src, "rb") as fi, open(part, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    os.replace(part, dest)


def inspect_text(path):
    """Return (header_nodes, header_edges, data_lines) by streaming the file once."""
    nodes = edges = None
    lines = 0
    with open(path, "rb") as f:
        for raw in f:
            if raw.startswith(b"#"):
                m = re.search(rb"Nodes:\s*(\d+)\s+Edges:\s*(\d+)", raw)
                if m:
                    nodes, edges = int(m.group(1)), int(m.group(2))
            elif raw.strip():
                lines += 1
    return nodes, edges, lines


def verify(path, exp_nodes, exp_edges):
    nodes, edges, lines = inspect_text(path)
    ok = True
    if nodes is None:
        print("  WARNING: no '# Nodes: N Edges: M' header found (is this the right file?)")
        ok = False
    elif nodes != exp_nodes or edges not in (exp_edges, 2 * exp_edges):
        print(f"  WARNING: header says {nodes} nodes / {edges} edges, proposal expects {exp_nodes} / {exp_edges}")
        ok = False
    if edges is not None and lines != edges:
        print(f"  WARNING: {lines} data lines but header says {edges} edges (truncated download?)")
        ok = False
    if ok:
        print(f"  verified: {nodes} nodes, {edges} edge lines")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"datasets to fetch (default: {' '.join(DEFAULT)})")
    ap.add_argument("--all", action="store_true", help="fetch every dataset including com-orkut")
    ap.add_argument("--list", action="store_true", help="list datasets and exit")
    ap.add_argument("--dir", default=os.path.join(ROOT, "data"), help="output directory (default: data/)")
    ap.add_argument("--force", action="store_true", help="download again even if the .txt exists")
    ap.add_argument("--keep-gz", action="store_true", help="keep the .txt.gz after decompressing")
    ap.add_argument("--no-verify", action="store_true", help="skip the header/line-count check")
    ap.add_argument("--convert", action="store_true", help="build data/*.csr with ./convert (run `make convert` first)")
    ap.add_argument("--mirror", default=BASE, help=f"base URL (default {BASE}); file:// URLs work for local copies")
    a = ap.parse_args()

    if a.list:
        for k, (u, f, n, e) in DATASETS.items():
            print(f"{k:11s} {n:>10,} nodes {e:>12,} edges   {a.mirror.rstrip('/')}/{u}")
        return 0
    names = list(DATASETS) if a.all else (a.names or DEFAULT)
    bad = [n for n in names if n not in DATASETS]
    if bad:
        print(f"unknown dataset(s): {bad}; choose from {list(DATASETS)}")
        return 2
    os.makedirs(a.dir, exist_ok=True)
    mirror = a.mirror if a.mirror.endswith("/") else a.mirror + "/"

    failed = []
    for name in names:
        url_path, txt_name, n_nodes, n_edges = DATASETS[name]
        txt = os.path.join(a.dir, txt_name)
        gz = txt + ".gz"
        print(f"== {name}")
        if os.path.exists(txt) and not a.force:
            print(f"  {os.path.relpath(txt, ROOT)} already exists (use --force to redownload)")
        else:
            if not os.path.exists(gz) or a.force:
                if not download(mirror + url_path, gz):
                    print(f"  FAILED to download {name}. Get {mirror + url_path} manually and put it in {a.dir}")
                    failed.append(name)
                    continue
            else:
                print(f"  using existing {os.path.relpath(gz, ROOT)}")
            try:
                print("  decompressing ...")
                gunzip(gz, txt)
            except Exception as e:
                print(f"  FAILED to decompress ({e}); the .gz may be corrupt, rerun with --force")
                failed.append(name)
                continue
            if not a.keep_gz and os.path.exists(gz):
                os.remove(gz)
        if not a.no_verify and not verify(txt, n_nodes, n_edges):
            print(f"  -> rerun with --force to download {name} again (or --no-verify if you used a different copy)")
            failed.append(name)
            continue
        if a.convert:
            exe = os.path.join(ROOT, "convert" + (".exe" if os.name == "nt" else ""))
            if not os.path.exists(exe):
                print("  ./convert not built yet: run `make convert`, then rerun with --convert")
            else:
                csr = os.path.splitext(txt)[0] + ".csr"
                subprocess.run([exe, txt, csr], check=False)

    print()
    if failed:
        print("Problems with: " + ", ".join(failed))
        return 1
    print("Done. Example:  ./mis --graph bin:data/web-Google.csr --threads 1,2,4,8 --runs 10"
          "   (or file:data/web-Google.txt without the cache)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
