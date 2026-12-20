#!/usr/bin/env python3
"""Downloads the TSPLIB and CVRPLIB instances listed in instances.json and checks their SHA-256.

usage: fetch_instances.py [DATA_DIR]   (default: ~/data/datasets/libga/realistic)
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "data" / "datasets" / "libga" / "realistic"
manifest = json.loads((here / "instances.json").read_text())
for group in ("tsplib", "cvrplib"):
    for inst in manifest[group]:
        dest = data / inst["file"]
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(inst["url"], timeout=60) as r:
                dest.write_bytes(r.read())
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest != inst["sha256"]:
            sys.exit(f"SHA-256 mismatch for {dest}: {digest}")
        print("ok", inst["name"])
