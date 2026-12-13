"""Post-process only the opt-in offline build; the deployed site uses mkdocs.yml."""

import json
import re
from pathlib import Path


def json_script(value):
    return json.dumps(value, ensure_ascii=False).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def on_post_build(config):
    site_dir = Path(config["site_dir"])
    docs_dir = Path(config["docs_dir"])
    index = json.loads((site_dir / "search/search_index.json").read_text())
    (site_dir / "search/search_index.js").write_text(
        "var __index = " + json_script(index) + ";\n"
    )
    workers = list(site_dir.glob("assets/javascripts/workers/search.*.min.js"))
    if len(workers) != 1:
        raise RuntimeError(f"Expected one search worker, found {len(workers)}")
    worker_source = workers[0].read_text()
    sculpture_source = json_script(
        (docs_dir / "assets/images/hero/frontier-sculpture.svg").read_text()
    )
    bundle_pattern = re.compile(r'<script src="(?P<prefix>[^\"]*)assets/javascripts/bundle\.[^\"]+\.js"></script>')
    sculpture_pattern = re.compile(r'<img\b[^>]*\bdata-sculpture\b[^>]*>')

    for page in site_dir.rglob("*.html"):
        html = page.read_text()
        match = bundle_pattern.search(html)
        if not match:
            continue
        prefix = match.group("prefix")
        if prefix == "/":
            depth = len(page.relative_to(site_dir).parent.parts)
            prefix = "../" * depth or "./"
            base = prefix.rstrip("/") or "."
            html = re.sub(r'\b(?:href|src)="/', lambda match: match.group(0)[:-1] + prefix, html)
            html = html.replace('new URL("/",location)', f'new URL("{prefix}",location)')
            html = html.replace('"base": "/"', f'"base": "{base}"')
            html = html.replace('"search": "/assets/', f'"search": "{prefix}assets/')
            match = bundle_pattern.search(html)
        bootstrap = (
            f'<script src="{prefix}search/search_index.js"></script>\n'
            f'<script type="application/json" id="cf-offline-search-worker">{json_script(worker_source)}</script>\n'
            f'<script src="{prefix}javascripts/offline.js"></script>\n'
        )
        html = html[:match.start()] + bootstrap + html[match.start():]
        if "data-sculpture" in html:
            embedded = f'<script type="application/json" id="cf-frontier-sculpture-source">{sculpture_source}</script>'
            html, count = sculpture_pattern.subn(lambda match: match.group(0) + embedded, html, count=1)
            if count != 1:
                raise RuntimeError(f"Could not embed the sculpture in {page}")
        page.write_text(html)

    print(f"Offline-ready HTML written to {site_dir / 'index.html'}")
