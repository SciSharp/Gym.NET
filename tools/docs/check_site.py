"""Check the rendered DocFX site, including generated API and gallery links, without a network connection."""

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


SITE = Path(__file__).resolve().parents[2] / "docs/website-src/_site"


class Page(HTMLParser):
    """Collect targets and outgoing links from one page, preserving case even on Windows."""

    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.duplicates = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if not value:
                continue
            if key == "id":
                if value in self.ids:
                    self.duplicates.add(value)
                self.ids.add(value)
            elif key in ("href", "src", "poster", "data-trace"):
                self.links.append(value)


def check():
    files = {path.relative_to(SITE).as_posix() for path in SITE.rglob("*") if path.is_file()}
    pages = {name: Page(SITE / name) for name in sorted(files) if name.endswith(".html")}
    if "index.html" not in pages or "api/index.html" not in pages:
        raise SystemExit("Build the site with docfx docs/docfx.json before checking it.")

    # The gallery reads these paths at runtime, relative to the site root.
    gallery = json.loads((SITE / "images/envs/envs.json").read_text(encoding="utf-8"))
    for env in gallery:
        for key in ("docs", "api", "loop", "poster", "screen"):
            pages["index.html"].links.append(env[key])

    errors = set()
    for name, page in pages.items():
        for anchor in page.duplicates:
            errors.add(f"{name}: duplicate id {anchor}")
        for link in page.links:
            url = urlsplit(urljoin("/Gym.NET/" + name, link))
            path = unquote(url.path)
            if url.netloc or url.scheme:
                if url.netloc == "github.com" and "/Gym.NET/blob/" in path and "/obj/" in path:
                    errors.add(f"{name}: generated source is absent from GitHub: {link}")
                if url.netloc == "learn.microsoft.com" and "/system.valuetuple-" in path and "-." in path:
                    errors.add(f"{name}: tuple field has no standalone reference: {link}")
                continue

            target = path.removeprefix("/Gym.NET/")
            if path.endswith("/"):
                target += "index.html"
            if target not in files:
                errors.add(f"{name}: missing target {link}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                errors.add(f"{name}: missing anchor {link}")

    print(f"Checked {len(pages)} HTML files and {len(gallery)} gallery entries.")
    if errors:
        raise SystemExit("\n".join(sorted(errors)))


if __name__ == "__main__":
    check()
