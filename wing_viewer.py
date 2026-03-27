#!/usr/bin/env python3
"""Interactive Heliconius wing image viewer — single-file HTTP app."""

import io
import json
import os
import sys
from functools import lru_cache
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs

import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "heliconius_wings_metadata_fixed.csv")
CROP_BASE = "/scratch/park/data/Heliconius_Wings"
ALLOWED_PREFIXES = ("/scratch/park/data/",)
FILTER_FIELDS = ["species", "subspecies", "Sex", "hybrid_stat", "mimic_group"]
PORT = 8765

# ---------------------------------------------------------------------------
# Image resizing cache
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _resized_jpeg(file_path, max_width):
    """Return (jpeg_bytes, content_type) downscaled to max_width."""
    img = Image.open(file_path)
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=75)
    return buf.getvalue()

# ---------------------------------------------------------------------------
# Load data once
# ---------------------------------------------------------------------------
print(f"Loading {CSV_PATH} ...")
DF = pd.read_csv(CSV_PATH)
# Only keep rows with successful segmentation
DF = DF[DF["success"] == True].reset_index(drop=True)
print(f"  {len(DF)} images with successful segmentation")

FILTER_OPTIONS = {}
for field in FILTER_FIELDS:
    vals = sorted(DF[field].dropna().unique().tolist())
    FILTER_OPTIONS[field] = [str(v) for v in vals]

# ---------------------------------------------------------------------------
# HTML page
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Heliconius Wing Viewer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: system-ui, -apple-system, sans-serif; background: #f5f5f5; color: #333; }
header { background: #2c3e50; color: white; padding: 16px 24px; display: flex; align-items: center; gap: 16px; }
header h1 { font-size: 1.3rem; font-weight: 600; }
.controls { background: white; padding: 16px 24px; border-bottom: 1px solid #ddd;
            display: flex; flex-wrap: wrap; align-items: end; gap: 12px; }
.filter-group { display: flex; flex-direction: column; gap: 3px; }
.filter-group label { font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #666; }
.filter-group select { padding: 6px 8px; border: 1px solid #ccc; border-radius: 4px; font-size: 0.85rem; min-width: 140px; }
#btn-next { padding: 8px 20px; background: #2980b9; color: white; border: none; border-radius: 4px;
            font-size: 0.9rem; font-weight: 600; cursor: pointer; align-self: end; }
#btn-next:hover { background: #2471a3; }
#status { font-size: 0.85rem; color: #555; align-self: end; padding-bottom: 6px; }
#gallery { padding: 24px; display: flex; flex-direction: column; gap: 32px; }
.specimen { background: white; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); overflow: hidden; }
.specimen-header { padding: 12px 16px; background: #ecf0f1; font-size: 0.85rem; line-height: 1.5; }
.specimen-header strong { color: #2c3e50; }
.full-image { text-align: center; padding: 12px; background: #fafafa; border-bottom: 1px solid #eee; }
.full-image img { max-width: 100%; max-height: 600px; object-fit: contain; }
.crops { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; padding: 12px; }
.crop-cell { text-align: center; }
.crop-cell img { max-width: 100%; max-height: 300px; object-fit: contain; border: 1px solid #eee; border-radius: 4px; }
.crop-cell .crop-label { font-size: 0.75rem; color: #888; margin-top: 4px; }
.loading { text-align: center; padding: 60px; color: #999; font-size: 1.1rem; }
</style>
</head>
<body>
<header><h1>Heliconius Wing Viewer</h1></header>
<div class="controls" id="controls"></div>
<div id="gallery"><div class="loading">Click "Next Batch" to load images</div></div>

<script>
const FILTER_FIELDS = [];
let filterOptions = {};

async function init() {
    const resp = await fetch('/api/filters');
    filterOptions = await resp.json();
    const controls = document.getElementById('controls');
    for (const [field, values] of Object.entries(filterOptions)) {
        FILTER_FIELDS.push(field);
        const div = document.createElement('div');
        div.className = 'filter-group';
        div.innerHTML = `<label>${field}</label>
            <select id="f-${field}"><option value="">All</option>
            ${values.map(v => `<option value="${v}">${v}</option>`).join('')}
            </select>`;
        controls.appendChild(div);
    }
    const btn = document.createElement('button');
    btn.id = 'btn-next'; btn.textContent = 'Next Batch';
    btn.onclick = loadBatch;
    controls.appendChild(btn);
    const status = document.createElement('span');
    status.id = 'status';
    controls.appendChild(status);
}

function imgUrl(path, maxw) {
    return '/api/image?path=' + encodeURIComponent(path) + '&maxw=' + (maxw || 1200);
}

async function loadBatch() {
    const params = new URLSearchParams();
    for (const f of FILTER_FIELDS) {
        const v = document.getElementById('f-' + f).value;
        if (v) params.set(f, v);
    }
    document.getElementById('gallery').innerHTML = '<div class="loading">Loading...</div>';
    const resp = await fetch('/api/batch?' + params.toString());
    const data = await resp.json();
    document.getElementById('status').textContent = `${data.total} matching images`;
    const gallery = document.getElementById('gallery');
    gallery.innerHTML = '';
    if (data.specimens.length === 0) {
        gallery.innerHTML = '<div class="loading">No images match the current filters</div>';
        return;
    }
    for (const s of data.specimens) {
        const div = document.createElement('div');
        div.className = 'specimen';
        const cropNames = ['Upper Left', 'Upper Right', 'Lower Left', 'Lower Right'];
        const cropKeys = ['crop_upper_left', 'crop_upper_right', 'crop_lower_left', 'crop_lower_right'];
        div.innerHTML = `
            <div class="specimen-header">
                <strong>${s.species}</strong> — ${s.subspecies} &nbsp;|&nbsp;
                Sex: ${s.Sex} &nbsp;|&nbsp; Hybrid: ${s.hybrid_stat} &nbsp;|&nbsp;
                Mimic group: ${s.mimic_group} &nbsp;|&nbsp; Locality: ${s.Locality} &nbsp;|&nbsp;
                CAMID: ${s.CAMID} &nbsp;|&nbsp; File: ${s.filename}
            </div>
            <div class="full-image">
                <img src="${imgUrl(s.path, 800)}" alt="Full image">
            </div>
            <div class="crops">
                ${cropKeys.map((k, i) => `
                    <div class="crop-cell">
                        <img src="${imgUrl(s[k], 300)}" alt="${cropNames[i]}">
                        <div class="crop-label">${cropNames[i]}</div>
                    </div>
                `).join('')}
            </div>`;
        gallery.appendChild(div);
    }
}

init();
</script>
</body>
</html>"""

# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # quiet

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, html):
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path == "/":
            self._html(HTML_PAGE)

        elif path == "/api/filters":
            self._json(FILTER_OPTIONS)

        elif path == "/api/batch":
            df = DF.copy()
            for field in FILTER_FIELDS:
                if field in params:
                    df = df[df[field].astype(str) == params[field][0]]
            total = len(df)
            sample = df.sample(n=min(3, total)) if total > 0 else df
            specimens = []
            for _, row in sample.iterrows():
                rec = {
                    "species": str(row.get("species", "")),
                    "subspecies": str(row.get("subspecies", "")),
                    "Sex": str(row.get("Sex", "")),
                    "hybrid_stat": str(row.get("hybrid_stat", "")),
                    "mimic_group": str(row.get("mimic_group", "")),
                    "Locality": str(row.get("Locality", "")),
                    "CAMID": str(row.get("CAMID", "")),
                    "filename": str(row.get("filename", "")),
                    "path": str(row.get("path", "")),
                    "crop_upper_left": os.path.join(CROP_BASE, str(row.get("crop_upper_left", ""))),
                    "crop_upper_right": os.path.join(CROP_BASE, str(row.get("crop_upper_right", ""))),
                    "crop_lower_left": os.path.join(CROP_BASE, str(row.get("crop_lower_left", ""))),
                    "crop_lower_right": os.path.join(CROP_BASE, str(row.get("crop_lower_right", ""))),
                }
                specimens.append(rec)
            self._json({"total": total, "specimens": specimens})

        elif path == "/api/image":
            file_path = params.get("path", [None])[0]
            if not file_path:
                self._json({"error": "missing path"}, 400)
                return
            # Resolve to real path to prevent traversal
            real = os.path.realpath(file_path)
            if not any(real.startswith(p) for p in ALLOWED_PREFIXES):
                self._json({"error": "path not allowed"}, 403)
                return
            if not os.path.isfile(real):
                self._json({"error": "file not found"}, 404)
                return
            max_width = int(params.get("maxw", [1200])[0])
            max_width = min(max(max_width, 200), 4000)
            body = _resized_jpeg(real, max_width)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json({"error": "not found"}, 404)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    server = ThreadedHTTPServer(("0.0.0.0", port), Handler)
    print(f"Wing viewer running at http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()
