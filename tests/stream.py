import subprocess, http.server

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        proc = subprocess.Popen([
            'ffmpeg', '-f', 'v4l2', '-video_size', '640x480',
            '-i', '/dev/video0',
            '-f', 'mjpeg', '-q:v', '5', 'pipe:1'
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            buf = b''
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                start = buf.find(b'\xff\xd8')
                end = buf.find(b'\xff\xd9')
                if start != -1 and end != -1 and end > start:
                    jpg = buf[start:end+2]
                    buf = buf[end+2:]
                    self.wfile.write(
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n'
                        b'Content-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n'
                        + jpg + b'\r\n'
                    )
        except BrokenPipeError:
            proc.kill()
    def log_message(self, format, *args):
        pass

print("Stream at http://0.0.0.0:8080")
http.server.HTTPServer(('0.0.0.0', 8080), Handler).serve_forever()