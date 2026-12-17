"""
Construire l'index préconstruit de la démo publique (D21) dans un dossier, avec son manifeste.

Lancé chaque jour par .github/workflows/demo_index.yml, qui publie ensuite le dossier dans la
release GitHub `demo-index`. Utilisable aussi en local pour la première publication :

    poetry run python scripts/07-build_demo_index.py --out index/demo_release
"""

import argparse
import json
from pathlib import Path

from app.core.demo_index import build_published_index
from app.vectorstore.build import get_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "index/demo_release")
    args = parser.parse_args()
    manifest = build_published_index(args.out, get_embeddings())
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Index et manifeste écrits dans {args.out}")


if __name__ == "__main__":
    main()
