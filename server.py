#!/usr/bin/env python3
"""
Web server for CSV Cleaner - serves frontend and handles API requests.
"""
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import os
import sys
from pathlib import Path
import tempfile
import shutil
from urllib.parse import urlparse, parse_qs
import cgi

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from cleaner import clean_csv

class CSVHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).parent / "web"), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/health':
            self.send_json({"status": "ok"})
        elif parsed.path == '/' or parsed.path == '/index.html':
            self.path = '/index.html'
            super().do_GET()
        else:
            super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/clean':
            self.handle_clean()
        else:
            self.send_error(404)

    def handle_clean(self):
        content_type = self.headers.get('Content-Type', '')
        if 'multipart/form-data' not in content_type:
            self.send_json({"error": "Expected multipart/form-data"}, 400)
            return

        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={'REQUEST_METHOD': 'POST', 'CONTENT_TYPE': content_type}
            )

            file_field = form['file']
            if file_field is None or file_field.file is None:
                self.send_json({"error": "No file uploaded"}, 400)
                return

            # Save to temp file
            with tempfile.NamedTemporaryFile(mode='wb', suffix='.csv', delete=False) as tmp:
                shutil.copyfileobj(file_field.file, tmp)
                tmp_path = tmp.name

            try:
                result = clean_csv(tmp_path)
                self.send_json(result)
            finally:
                os.unlink(tmp_path)

        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, default=str).encode())

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8080))
    os.chdir(Path(__file__).parent)
    server = HTTPServer(('', port), CSVHandler)
    print(f"Server running on http://localhost:{port}")
    server.serve_forever()