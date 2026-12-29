import http.server,re
class H(http.server.BaseHTTPRequestHandler):
    def _h(s): s.send_response(200); s.send_header('Access-Control-Allow-Origin','http://127.0.0.1:8391'); s.send_header('Access-Control-Allow-Headers','*'); s.end_headers()
    def do_OPTIONS(s): s._h()
    def do_POST(s):
        n=re.sub('[^a-z0-9]','',s.path)[:20]; b=s.rfile.read(min(int(s.headers['Content-Length']),20_000_000)); open(f'out/sheets/{n}.jpg','wb').write(b); s._h()
    def log_message(s,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',8392),H).serve_forever()
