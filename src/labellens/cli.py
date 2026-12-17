"""labellens scan | bench | serve"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(prog="labellens", description="Read Indian food labels with local models")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="read one label photo")
    s.add_argument("image", type=Path)
    s.add_argument("--method", default="cascade")
    b = sub.add_parser("bench", help="benchmark methods against the gold set")
    b.add_argument("methods", nargs="+")
    b.add_argument("--limit", type=int)
    v = sub.add_parser("serve", help="run the web app and API")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8100)
    a = p.parse_args()

    if a.cmd == "scan":
        from .extract import run
        from .score import sanity_checks, traffic_lights

        ex = run(a.method, a.image.read_bytes())
        out = {
            "method": ex.method,
            "seconds": ex.seconds,
            "basis": ex.basis,
            "error": ex.error,
            "per_100": ex.nutrition.present(),
            "traffic_lights": {t.nutrient: t.level for t in traffic_lights(ex.nutrition)},
            "warnings": sanity_checks(ex.nutrition),
        }
        print(json.dumps(out, indent=2))
    elif a.cmd == "bench":
        from .bench import main as bench

        bench(a.methods, a.limit)
    else:
        import uvicorn

        uvicorn.run("labellens.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
