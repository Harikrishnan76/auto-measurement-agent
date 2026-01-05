from flask import Flask, render_template, request, Response
import os
from urllib.parse import urljoin

import requests

# Get the absolute path to the templates directory
template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'templates'))
app = Flask(__name__, template_folder=template_dir)

# Configuration
# Use 127.0.0.1 by default so the proxy can talk to the backend locally
# even when the browser is a phone on the LAN.
BACKEND_URL = os.environ.get('BACKEND_URL', 'http://127.0.0.1:8000').rstrip('/')

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/measurements')
def measurements():
    return render_template('capture.html', backend_url=BACKEND_URL)

@app.route('/virtual-tryon')
def virtual_tryon():
    return render_template('virtual_tryon.html', backend_url=BACKEND_URL)


@app.route('/uploads/<path:filename>')
def uploads_proxy(filename: str):
    """Proxy uploads from backend server."""
    upstream_url = f"{BACKEND_URL}/uploads/{filename}"
    try:
        resp = requests.get(upstream_url, timeout=30)
        if resp.status_code == 200:
            return Response(
                resp.content,
                mimetype=resp.headers.get('content-type', 'image/jpeg')
            )
        return Response("File not found", status=404)
    except requests.RequestException as exc:
        return Response(str(exc), status=502)


@app.route('/api/', defaults={'path': ''}, methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'])
@app.route('/api/<path:path>', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'])
def api_proxy(path: str):
    """Reverse-proxy browser requests to the FastAPI backend.

    This lets the UI call same-origin URLs (e.g. /api/calibrate/setup)
    which is friendlier for smartphones (no CORS, no hard-coded backend IP).
    """
    upstream_url = urljoin(f"{BACKEND_URL}/", path)

    # Forward most headers, but drop hop-by-hop and host-specific headers.
    hop_by_hop = {
        'connection',
        'keep-alive',
        'proxy-authenticate',
        'proxy-authorization',
        'te',
        'trailers',
        'transfer-encoding',
        'upgrade',
        'host',
        'content-length',
    }
    headers = {k: v for k, v in request.headers.items() if k.lower() not in hop_by_hop}

    try:
        upstream_resp = requests.request(
            method=request.method,
            url=upstream_url,
            params=request.args,
            data=request.get_data(),
            headers=headers,
            allow_redirects=False,
            timeout=120,
        )
    except requests.RequestException as exc:
        return Response(
            response=str(exc),
            status=502,
            mimetype='text/plain',
        )

    excluded = {'content-encoding', 'content-length', 'transfer-encoding', 'connection'}
    response_headers = [(k, v) for k, v in upstream_resp.headers.items() if k.lower() not in excluded]
    return Response(upstream_resp.content, status=upstream_resp.status_code, headers=response_headers)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 3000))
    use_https = os.environ.get('USE_HTTPS', '0').lower() in {'1', 'true', 'yes'}
    ssl_context = 'adhoc' if use_https else None
    app.run(host='0.0.0.0', port=port, debug=True, ssl_context=ssl_context)
