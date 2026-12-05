"""Launcher for PotholeVision web server (supports HTTP and LAN HTTPS for mobile cameras)."""

import argparse
from pathlib import Path
import uvicorn

from backend.ssl_helper import ensure_self_signed_cert, get_local_ips


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PotholeVision YOLO26 Web Application")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--https",
        action="store_true",
        help="Enable HTTPS with a local self-signed certificate (needed for mobile getUserMedia over LAN)",
    )
    args = parser.parse_args()

    protocol = "https" if args.https else "http"
    ips = get_local_ips()
    print("\n=== PotholeVision (Ultralytics YOLO26) ===")
    print(f"Local URL:   {protocol}://localhost:{args.port}")
    for ip in ips:
        if ip != "127.0.0.1":
            print(f"Network URL: {protocol}://{ip}:{args.port}")
    if args.https:
        print("Note: Accept the self-signed certificate warning on your phone to enable live mobile camera.")
    else:
        print("Tip: Pass --https if accessing live camera from a mobile phone over LAN.")
    print()

    kwargs: dict = {
        "app": "backend.main:app",
        "host": args.host,
        "port": args.port,
        "reload": False,
    }
    if args.https:
        cert_path, key_path = ensure_self_signed_cert(Path(__file__).resolve().parent / "data" / "certs")
        kwargs["ssl_certfile"] = str(cert_path)
        kwargs["ssl_keyfile"] = str(key_path)

    uvicorn.run(**kwargs)


if __name__ == "__main__":
    main()
