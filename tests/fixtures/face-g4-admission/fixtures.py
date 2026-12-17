"""Licensed face fixtures for the G4 admission (EXO-640).

Builds an image directory that `reference.py image|video DIR ...` reads: the
selected images plus `manifest.json`, which records, per image, where it came
from, under which licence, and its SHA-256. Nothing here is committed: the
images are face images, and the manifest names their sources.

Three sources, each with a licence that allows commercial use:

  sfhq-t2i  SFHQ-T2I (David Beniaguev), synthetic faces from text-to-image
            models. Dataset licence on Kaggle: MIT. Only images whose generator's
            licence leaves the output to the user are taken; by default SDXL
            (CreativeML Open RAIL++-M: "Licensor claims no rights in the Output").
            The generator is the file-name prefix (SDXL_image_0000123.jpg).

  commons   Wikimedia Commons files whose licence is CC0, public domain or
            CC BY / CC BY-SA, found by a CirrusSearch query. Each file's licence,
            author and page are read from its extmetadata. These are photographs
            of real people: copyright is licensed, personality rights are not.
            One request at a time, honouring Retry-After.

  local     Images the operator supplies, with one licence statement for the
            set (for example ChatGPT image generation, where OpenAI's Terms of
            Use assign the Output to the user). Each file's group is its name
            without trailing digits (E03.png -> E); optional CSV files add
            per-file columns, keyed by a `filename` column.

Run with Python 3.11+ and Pillow (the mediapipe venv has both):

  python -I fixtures.py sfhq-t2i SAMPLE_ZIP OUT [--generators SDXL] [--limit N]
  python -I fixtures.py commons OUT [--query Q] [--limit N] [--width PX]
  python -I fixtures.py local SRC OUT --source S --licence L [--meta CSV ...]
"""

import argparse
import csv
import hashlib
import html
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

from PIL import Image

USER_AGENT = (
    "myth-g4-fixtures/0.1 (face landmarker test fixtures; one request at a time)"
)
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
# Licences that allow commercial use; anything else is skipped.
COMMONS_LICENCES = re.compile(
    r"^(CC0|Public domain|PD.*|CC BY(-SA)? \d(\.\d)?)$", re.IGNORECASE
)
# Generators whose licence leaves the output to the user (read and recorded).
GENERATOR_LICENCES = {
    "SDXL": "CreativeML Open RAIL++-M (stabilityai/stable-diffusion-xl-base-1.0): "
    "Licensor claims no rights in the Output",
}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write(out: Path, entries: list, source: dict) -> None:
    (out / "manifest.json").write_text(
        json.dumps({"source": source, "images": entries}, indent=1)
    )
    print(f"{len(entries)} images -> {out}")


def sfhq_t2i(a) -> None:
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    unknown = set(a.generators) - GENERATOR_LICENCES.keys()
    assert not unknown, f"no recorded output licence for {unknown}"
    entries = []
    with zipfile.ZipFile(a.zip) as z:
        for name in sorted(z.namelist()):
            gen = Path(name).name.rsplit("_image_", 1)[0]
            if gen not in a.generators or not name.lower().endswith(".jpg"):
                continue
            data = z.read(name)
            # Decode once to be sure it is an image; keep the original bytes.
            Image.open(io.BytesIO(data)).verify()
            fname = Path(name).name
            (out / fname).write_bytes(data)
            entries.append(
                {
                    "file": fname,
                    "sha256": sha256(data),
                    "generator": gen,
                    "licence": "MIT (SFHQ-T2I dataset, Kaggle)",
                    "output_licence": GENERATOR_LICENCES[gen],
                }
            )
            if len(entries) == a.limit:
                break
    write(
        out,
        entries,
        {
            "dataset": "SFHQ-T2I",
            "kaggle": "selfishgene/sfhq-t2i-synthetic-faces-from-text-2-image-models",
            "archive": a.zip.name,
            "archive_sha256": sha256(a.zip.read_bytes()),
            "generators": a.generators,
        },
    )


class Polite:
    """GET one URL at a time, with a minimum gap and Retry-After on 429."""

    def __init__(self, gap_s: float):
        self.gap_s = gap_s
        self.last = 0.0

    def get(self, url: str, tries: int = 4) -> bytes:
        for _ in range(tries):
            wait = self.last + self.gap_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                retry = int(e.headers.get("Retry-After", "60"))
                print(f"429, waiting {retry} s", flush=True)
                time.sleep(retry)
        raise RuntimeError(f"still rate limited: {url}")


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def commons(a) -> None:
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    http = Polite(a.gap)
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": a.query,
        "gsrlimit": "50",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|sha1|mime",
        "iiurlwidth": str(a.width),
    }
    entries, seen, cont = [], set(), {}
    while len(entries) < a.limit:
        url = COMMONS_API + "?" + urllib.parse.urlencode({**params, **cont})
        page = json.loads(http.get(url))
        for p in sorted(
            page.get("query", {}).get("pages", {}).values(), key=lambda p: p["index"]
        ):
            info = (p.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            licence = plain(meta.get("LicenseShortName", {}).get("value", ""))
            if p["title"] in seen or info.get("mime") != "image/jpeg":
                continue
            seen.add(p["title"])
            if not COMMONS_LICENCES.match(licence):
                continue
            data = http.get(info["thumburl"])
            Image.open(io.BytesIO(data)).verify()
            fname = f"commons_{len(entries):04d}.jpg"
            (out / fname).write_bytes(data)
            entries.append(
                {
                    "file": fname,
                    "sha256": sha256(data),
                    "title": p["title"],
                    "page": info.get("descriptionurl"),
                    "original_sha1": info.get("sha1"),
                    "licence": licence,
                    "licence_url": plain(meta.get("LicenseUrl", {}).get("value", "")),
                    "author": plain(meta.get("Artist", {}).get("value", "")),
                    "attribution_required": plain(
                        meta.get("AttributionRequired", {}).get("value", "")
                    ),
                }
            )
            print(fname, licence, p["title"], flush=True)
            if len(entries) == a.limit:
                break
        if "continue" not in page:
            break
        cont = page["continue"]
    write(
        out,
        entries,
        {"site": "commons.wikimedia.org", "query": a.query, "width": a.width},
    )


def local(a) -> None:
    """Images the operator supplies (for example, generated to the prompt list
    in README.md): every image in SRC, in file-name order, with one licence
    statement for the set and optional per-file columns from CSV files."""
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {}
    for csv_path in a.meta:
        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                meta.setdefault(row.pop("filename"), {}).update(row)
    entries = []
    for path in sorted(a.src.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        data = path.read_bytes()
        Image.open(io.BytesIO(data)).verify()
        (out / path.name).write_bytes(data)
        entry = {
            "file": path.name,
            "sha256": sha256(data),
            "group": path.stem.rstrip("0123456789"),
            "licence": a.licence,
        }
        entry.update(meta.get(path.name, {}))
        entries.append(entry)
    write(out, entries, {"source": a.source, "licence": a.licence})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    lo = sub.add_parser("local")
    lo.add_argument("src", type=Path)
    lo.add_argument("out", type=Path)
    lo.add_argument("--source", required=True, help="where the images came from")
    lo.add_argument(
        "--licence", required=True, help="the licence statement for the set"
    )
    lo.add_argument(
        "--meta",
        type=Path,
        nargs="*",
        default=[],
        help="CSV files with a filename column; other columns go into the manifest",
    )
    s = sub.add_parser("sfhq-t2i")
    s.add_argument("zip", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--generators", nargs="+", default=["SDXL"])
    s.add_argument("--limit", type=int, default=100)
    c = sub.add_parser("commons")
    c.add_argument("out", type=Path)
    c.add_argument(
        "--query",
        default="portrait face haswbstatement:P275=Q6938433 filetype:bitmap",
        help="CirrusSearch query; the default asks for CC0 (P275=Q6938433) bitmaps",
    )
    c.add_argument("--limit", type=int, default=50)
    c.add_argument("--width", type=int, default=1024)
    c.add_argument("--gap", type=float, default=2.0, help="seconds between requests")
    a = ap.parse_args()
    {"sfhq-t2i": sfhq_t2i, "commons": commons, "local": local}[a.mode](a)


if __name__ == "__main__":
    main()
