"""Téléchargement de rapports publics pour tester le pipeline d'ingestion.

Usage :
    # Lit scripts/samples.json et télécharge tous les documents listés
    python scripts/download_samples.py

    # Télécharge une URL ad-hoc dans data/raw/
    python scripts/download_samples.py --url https://exemple.com/rapport.pdf

    # Télécharge avec un nom de fichier custom
    python scripts/download_samples.py --url ... --name mon_rapport.pdf

Note :
    Les URLs hardcodées dans samples.json sont des exemples. Si elles ne
    fonctionnent plus, cherche les rapports d'enregistrement universels
    sur les sites investisseurs des entreprises ou sur AMF BDIF
    (https://bdif.amf-france.org/).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx
from tqdm import tqdm

from src.config.logging import get_logger
from src.config.settings import settings

logger = get_logger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_0) AppleWebKit/537.36 "
    "(KHTML, like Gecko) ESG_RAG-Academic/0.1"
)

DEFAULT_SAMPLES = Path(__file__).parent / "samples.json"


def download(url: str, dest: Path, timeout: float = 60.0) -> bool:
    """Télécharge un fichier en streaming avec barre de progression."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/pdf, */*"}
    try:
        with httpx.stream(
            "GET", url, follow_redirects=True, timeout=timeout, headers=headers
        ) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0))
            with dest.open("wb") as f, tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
            ) as pbar:
                for chunk in resp.iter_bytes(chunk_size=1 << 14):
                    f.write(chunk)
                    pbar.update(len(chunk))
    except (httpx.HTTPError, OSError) as exc:
        logger.error("download.failed", url=url, error=str(exc))
        if dest.exists():
            dest.unlink()
        return False

    if dest.stat().st_size < 1024:
        logger.error("download.too_small", url=url, size=dest.stat().st_size)
        dest.unlink()
        return False

    logger.info("download.ok", url=url, dest=str(dest), size=dest.stat().st_size)
    return True


def filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name or "document.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def download_from_manifest(manifest_path: Path, raw_dir: Path) -> dict[str, bool]:
    """Télécharge tous les documents listés dans samples.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest introuvable : {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = data.get("documents", [])
    results: dict[str, bool] = {}
    for entry in docs:
        url = entry["url"]
        name = entry.get("name") or filename_from_url(url)
        dest = raw_dir / name
        if dest.exists():
            print(f"= {name} déjà présent, skip")
            results[name] = True
            continue
        ok = download(url, dest)
        results[name] = ok
        print(f"{'✓' if ok else '✗'} {name}")
    return results


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Télécharge des rapports publics dans data/raw/.")
    parser.add_argument("--url", help="URL d'un PDF à télécharger")
    parser.add_argument("--name", help="Nom de fichier de sortie (sinon dérivé de l'URL)")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_SAMPLES,
        help=f"Manifest JSON listant des URLs (défaut: {DEFAULT_SAMPLES.name})",
    )
    args = parser.parse_args(argv)

    settings.raw_dir.mkdir(parents=True, exist_ok=True)

    if args.url:
        name = args.name or filename_from_url(args.url)
        ok = download(args.url, settings.raw_dir / name)
        return 0 if ok else 1

    results = download_from_manifest(args.manifest, settings.raw_dir)
    if not results:
        print("Manifest vide", file=sys.stderr)
        return 1
    n_ok = sum(results.values())
    print(f"\n{n_ok}/{len(results)} documents téléchargés dans {settings.raw_dir}")
    return 0 if n_ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(_main())
