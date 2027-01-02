"""Check the rendered DocFX site, including generated API and gallery links, without a network connection."""

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


SITE = Path(__file__).resolve().parents[2] / "docs/website-src/_site"


class Page(HTMLParser):
    """Collect links, anchors and DocFX's sidebar reference from a rendered page.

    Keep the raw paths so the checker can resolve them relative to each page
    and detect case mismatches even on Windows.
    """

    def __init__(self, path):
        """Read the generated HTML once and retain the facts used by the offline checks.

        Args:
            path: Path to a UTF-8 HTML file under the site output directory.

        Raises:
            OSError: The page cannot be read.
            UnicodeDecodeError: The page is not valid UTF-8.
        """
        super().__init__()
        self.toc = None
        self.ids = set()
        self.duplicates = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        """Record DocFX navigation metadata alongside ordinary links and anchors.

        Args:
            tag: Lowercase element name from HTMLParser.
            attrs: Parsed attribute pairs, with None for valueless attributes.

        Returns:
            None. Pages without a sidebar keep a null TOC reference.
        """
        # The browser reads this metadata to choose its menu and saved state.
        # Checking only the TOC files misses pages that select a different tree.
        if tag == "meta" and ("name", "docfx:tocrel") in attrs:
            self.toc = dict(attrs).get("content")
        for key, value in attrs:
            if not value:
                continue
            if key == "id":
                if value in self.ids:
                    self.duplicates.add(value)
                self.ids.add(value)
            elif key in ("href", "src", "poster", "data-trace"):
                self.links.append(value)


def sidebar_errors():
    """Check the menu data that DocFX serves before readers apply their saved choices.

    The full Docs menu and the environment list it embeds resolve links from
    different directories. Compare paths relative to Docs so a partial include
    or a link to the gallery alone cannot pass as the complete list.

    Returns:
        A set of navigation errors, empty when every section opens by default
        and Docs ends with the full environment list.

    Raises:
        OSError: A required sidebar file is missing or unreadable.
        ValueError: A file contains invalid UTF-8 or malformed JSON.
        KeyError: A DocFX menu lacks its required items or a group name.
        TypeError: A menu or its children have an unexpected structure.
    """
    errors = set()
    menus = {}
    for path in ("docs/toc.json", "docs/environments/toc.json", "api/toc.json"):
        items = json.loads((SITE / path).read_text(encoding="utf-8-sig"))["items"]
        menus[path] = items
        pending = list(items)
        while pending:
            item = pending.pop()
            children = item.get("items")
            if children:
                if item.get("expanded") is not True:
                    errors.add(f"{path}: {item['name']} starts collapsed")
                pending.extend(children)

    docs = menus["docs/toc.json"]
    if not docs or docs[-1].get("name") != "Environments":
        errors.add("Docs must end with the Environments section")
    else:
        expected = menus["docs/environments/toc.json"]
        embedded = docs[-1].get("items", [])
        if [entry["name"] for entry in embedded] != [entry["name"] for entry in expected]:
            errors.add("Docs must include the environment overview and all families in order")
        for group, source in zip(embedded, expected):
            links = [entry["href"] for entry in group.get("items", [group])]
            targets = [urljoin("environments/", entry["href"]) for entry in source.get("items", [source])]
            if links != targets:
                errors.add(f"Docs has different links for Environments / {source['name']}")
    return errors


def check():
    """Run the offline checks against the complete site before publishing it.

    Returns:
        None. Prints a summary and reports page and sidebar problems together.

    Raises:
        SystemExit: The site has not been built or a check failed.
        OSError: A generated file is unreadable.
        ValueError: A file, gallery record, sidebar or URL cannot be decoded.
        KeyError: A required gallery or sidebar field is missing.
        TypeError: A generated data file has an unexpected structure.
    """
    files = {path.relative_to(SITE).as_posix() for path in SITE.rglob("*") if path.is_file()}
    pages = {name: Page(SITE / name) for name in sorted(files) if name.endswith(".html")}
    if "index.html" not in pages or "api/index.html" not in pages:
        raise SystemExit("Build the site with docfx docs/docfx.json before checking it.")

    # The gallery reads these paths at runtime, relative to the site root.
    gallery = json.loads((SITE / "images/envs/envs.json").read_text(encoding="utf-8"))
    for env in gallery:
        for key in ("docs", "api", "loop", "poster", "screen"):
            pages["index.html"].links.append(env[key])

    errors = sidebar_errors()
    for name, page in pages.items():
        # toc.html files are navigation fragments. Every Docs article, including
        # the gallery and nested manuals, must select the same full sidebar.
        if name.startswith("docs/") and not name.endswith("/toc.html"):
            if urljoin(name, page.toc or "") != "docs/toc.html":
                errors.add(f"{name}: expected the full Docs sidebar, got {page.toc!r}")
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
