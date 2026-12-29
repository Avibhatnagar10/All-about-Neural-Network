"""Start a loopback-only lab, choosing a free port if another lab is open."""
import socket
import webbrowser
import uvicorn
from backend.api import app

if __name__ == "__main__":
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 8765))
        except OSError:
            listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        url = f"http://127.0.0.1:{port}/"
        print(f"Open {url}  (Ctrl+C to stop)")
        webbrowser.open(url)
        uvicorn.Server(uvicorn.Config(app, port=port)).run(sockets=[listener])

