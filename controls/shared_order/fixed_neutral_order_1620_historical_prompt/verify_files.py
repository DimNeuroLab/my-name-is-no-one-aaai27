#!/usr/bin/env python3
"""Check the frozen package files against package_manifest.json; offline."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root/'package_manifest.json').read_text())
for record in manifest:
    data = (root/record['path']).read_bytes()
    if len(data) != record['size_bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
        raise SystemExit('Integrity failure: '+record['path'])
print(f'PASS: {len(manifest)} frozen package files match their byte sizes and SHA-256 values.')
