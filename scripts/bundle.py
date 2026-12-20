"""Assemble a standalone HTML demo from the same tested modules and model files."""

import argparse
import base64
import html
import json
import re
from pathlib import Path

DOCS = Path("docs")


def b64(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def module(filename, identifiers):
    source = (DOCS / filename).read_text().replace("export function ", "function ")
    names = ", ".join(identifiers)
    return (
        "const {" + names + "}=(()=>{\n" + source + "\nreturn {" + names + "};\n})();\n"
    )


def build(path):
    page = (DOCS / "index.html").read_text()
    style = (DOCS / "style.css").read_text()
    for font in (DOCS / "assets").glob("*.woff2"):
        style = style.replace(
            "assets/" + font.name, "data:font/woff2;base64," + b64(font)
        )
    page = page.replace(
        "./mark.svg", "data:image/svg+xml;base64," + b64(DOCS / "mark.svg")
    )
    page = page.replace('href="./" class="brand"', 'href="#" class="brand"')
    page, n = re.subn(
        r'<link rel="stylesheet" href="\./style\.css"\s*/?>',
        lambda _: "<style>" + style + "</style>",
        page,
    )
    if n != 1:
        raise ValueError("stylesheet placeholder missing")
    assets = {}
    for name in ("archive.bin", "basis.bin", "land.txt", "model.json", "summary.json"):
        file = DOCS / name
        assets[name] = b64(file) if file.suffix == ".bin" else file.read_text()
    js = "const assets=" + json.dumps(assets, separators=(",", ":")) + ";\n"
    js += module("model.mjs", ["createOcean"])
    js += module("map.mjs", ["makeChart", "scale", "latitude", "longitude"])
    app = (DOCS / "app.mjs").read_text()
    app = app[app.index("const $") :]
    app = (
        app[: app.index("async function loadAsset")]
        + """
    async function loadAsset(name,kind="json"){
      if(!Object.hasOwn(assets,name))throw Error("Missing embedded asset");
      const data=assets[name];
      if(kind==="arrayBuffer")return Uint8Array.from(atob(data),c=>c.charCodeAt(0)).buffer;
      return kind==="text"?data:JSON.parse(data);
    }
    """
        + app[app.index("async function checked") :]
    )
    js += app
    if "import.meta" in js or "</script" in js:
        raise ValueError("unexpected content in bundled JavaScript")
    page, n = re.subn(
        r'<script type="module" src="\./app\.mjs"></script>',
        lambda _: '<script type="module">' + js + "</script>",
        page,
    )
    if n != 1:
        raise ValueError("script placeholder missing")
    licenses = [
        Path("NOTICE.md"),
        Path("LICENSE"),
        *sorted((DOCS / "assets").glob("*-LICENSE.txt")),
    ]
    contents = html.escape("\n\n".join(p.read_text() for p in licenses))
    page = page.replace(
        "</main>",
        '<details style="color:var(--slate);padding-bottom:24px;font-size:12px"><summary style="cursor:pointer">Offline file · licenses and credits</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + contents
        + "</pre></details></main>",
    )
    if any(key in page for key in ('src="./', 'url("assets/', "file://", "/Users/")):
        raise ValueError("unexpected local path in output")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(page)
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="?", type=Path, default=Path("dist/BuoyScope.html"))
    build(cli.parse_args().path)
