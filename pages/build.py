"""Build the self-contained TopNMF GitHub Pages site in dist/pages/.

Requires only ``markdown-it-py`` and ``Pygments`` (see ``pages/requirements.txt``).
Stamps local CSS/JS asset URLs with SHA-256 content hashes (``?v=...``).
Run from the repository root:

    python -X utf8 pages/build.py
"""

from __future__ import annotations

import hashlib
import json
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from shutil import rmtree
from urllib.parse import unquote, urljoin, urlsplit

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

from figure import diagrams

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = ROOT / "docs"
OUT = ROOT / "dist" / "pages"
REPO = "https://github.com/shizuo-kaji/TopNMF"

CHAPTERS: dict[str, str] = {
    "manual": "Overview",
    "model": "Model and objective",
    "persistence": "Persistence on grids",
    "periodicity": "Periodicity in signals",
    "graphs": "Graphs and cliques",
    "optimization": "Optimization",
    "selection": "Automatic selection",
    "evaluation": "Evaluation and benchmarks",
    "experiments": "Notebooks and videos",
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:10]


def code_block(source: str, lang: str) -> str:
    lang = lang or "text"
    lexer_name = "text" if lang in {"csv", "math"} else lang
    lexer = get_lexer_by_name(lexer_name)
    code = highlight(source, lexer, HtmlFormatter(nowrap=True)).rstrip("\n")
    label = {
        "python": "Python",
        "bash": "Shell",
        "text": "Text",
        "bibtex": "BibTeX",
    }.get(lang, lang)
    return (
        f'<div class="listing"><div class="listing-head">{escape(label)}'
        '<button class="copy" type="button">Copy</button></div>'
        f'<pre tabindex="0"><code>{code}</code></pre></div>\n'
    )


MD = MarkdownIt("commonmark", {"html": False}).enable("table")
MD.renderer.rules["fence"] = lambda tokens, i, *_: code_block(tokens[i].content, tokens[i].info)


def heading_slug(text: str) -> str:
    clean = text.replace("`", "")
    return re.sub(r"[^\w -]", "", clean.lower()).replace(" ", "-")


def chapter_link(href: str) -> str:
    path, _, fragment = href.partition("#")
    if path == "../README.md":
        return "index.html" + ("#" + fragment if fragment else "")
    if path.startswith("../"):
        return urljoin(f"{REPO}/blob/main/docs/", href)
    if path.endswith(".md") and "://" not in path:
        name = "manual" if path == "README.md" else path[:-3]
        return name + ".html" + ("#" + fragment if fragment else "")
    return href


def render_manual(name: str, search: list[list[str]]) -> tuple[str, str]:
    path = DOCS / ("README.md" if name == "manual" else f"{name}.md")
    tokens = MD.parse(path.read_text(encoding="utf-8"))
    toc: list[str] = []
    ids: set[str] = set()
    title = CHAPTERS[name]
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            heading = tokens[i + 1].content.replace("`", "")
            slug = heading_slug(heading)
            if slug in ids:
                raise ValueError(f"Duplicate heading in {path}: {heading}")
            ids.add(slug)
            token.attrSet("id", slug)
            if token.tag == "h1":
                title = heading
                anchor = f"{name}.html"
            else:
                anchor = f"{name}.html#{slug}"
                if token.tag == "h2":
                    toc.append(f'<a href="#{slug}">{escape(heading)}</a>')
            search.append([anchor, CHAPTERS[name], heading, ""])
        elif token.type == "fence":
            if search:
                search[-1][3] += token.content + " "
        elif token.type == "inline" and token.children:
            for child in token.children:
                if child.type == "link_open":
                    href = child.attrGet("href") or ""
                    child.attrSet("href", chapter_link(href))
                elif child.type in ("text", "code_inline") and search:
                    search[-1][3] += child.content + " "
    article = MD.renderer.render(tokens, MD.options, {})
    article = article.replace("<table>", '<div class="table-scroll" tabindex="0"><table>')
    article = article.replace("</table>", "</table></div>")
    nav_links = []
    for key, label in CHAPTERS.items():
        current = ' aria-current="page"' if key == name else ""
        nav_links.append(f'<a href="{key}.html"{current}>{escape(label)}</a>')
    template = (HERE / "manual.html").read_text(encoding="utf-8")
    content = (
        template.replace("{{CHAPTERS}}", "\n".join(nav_links))
        .replace("{{CHAPTER}}", escape(CHAPTERS[name]))
        .replace("{{ARTICLE}}", article)
        .replace("{{TOC}}", "<h2>On this page</h2>" + "".join(toc) if toc else "")
    )
    return title, content


class PageIndex(HTMLParser):
    """Collect IDs and local href/src references in a generated HTML page."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list = []
        self.page = page

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if value is None:
                continue
            if key == "id":
                if value in self.ids:
                    raise ValueError(f"{self.page}: duplicate id {value}")
                self.ids.add(value)
            elif key in ("src", "href", "srcset"):
                url = urlsplit(value)
                if not url.scheme and not url.netloc and not value.startswith("data:"):
                    self.links.append(url)


def check_html_links(pages: dict[str, PageIndex]) -> int:
    for name, page in pages.items():
        for link in page.links:
            target = unquote(link.path) or name
            if target not in pages and not (OUT / target).is_file():
                raise ValueError(f"{name}: missing file {target}")
            if link.fragment and target in pages and unquote(link.fragment) not in pages[target].ids:
                raise ValueError(f"{name}: missing anchor {link.geturl()}")
    return sum(len(page.links) for page in pages.values())


def check_markdown_links() -> int:
    """Validate relative links and anchors across README.md and docs/*.md."""
    md_files = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
    anchors_by_file: dict[Path, set[str]] = {}
    parsed_tokens: dict[Path, list] = {}
    for md_path in md_files:
        tokens = MD.parse(md_path.read_text(encoding="utf-8"))
        parsed_tokens[md_path] = tokens
        slugs: set[str] = set()
        for i, tok in enumerate(tokens):
            if tok.type == "heading_open":
                slugs.add(heading_slug(tokens[i + 1].content))
        anchors_by_file[md_path.resolve()] = slugs

    checked = 0
    for md_path in md_files:
        for tok in parsed_tokens[md_path]:
            if tok.type != "inline" or not tok.children:
                continue
            for child in tok.children:
                if child.type != "link_open":
                    continue
                href = child.attrGet("href") or ""
                url = urlsplit(href)
                if url.scheme or url.netloc:
                    continue
                if url.path:
                    target = (md_path.parent / unquote(url.path)).resolve()
                    if not target.exists():
                        raise ValueError(f"{md_path.relative_to(ROOT)}: missing target {href}")
                else:
                    target = md_path.resolve()
                if url.fragment and target in anchors_by_file:
                    if unquote(url.fragment) not in anchors_by_file[target]:
                        raise ValueError(f"{md_path.relative_to(ROOT)}: missing anchor {href}")
                checked += 1
    return checked


def _stamp_refs(text: str, refs: dict[str, str]) -> str:
    for name, digest in refs.items():
        text = text.replace(f'"{name}"', f'"{name}?v={digest}"')
    return text


def build() -> None:
    if OUT.exists():
        for child in OUT.iterdir():
            if child.is_dir():
                rmtree(child)
            else:
                child.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ".nojekyll").write_text("", encoding="utf-8")

    # Verify docs/images/*.svg stay byte-identical to pages/figure.py output
    for filename, svg in diagrams().items():
        disk_svg = (DOCS / "images" / filename).read_text(encoding="utf-8")
        if disk_svg != svg:
            raise SystemExit(f"docs/images/{filename} is stale. Run: python -X utf8 pages/figure.py")

    shell = (HERE / "shell.html").read_text(encoding="utf-8")
    raw_site_data = json.loads((HERE / "site_data.json").read_text(encoding="utf-8"))
    # Strip figure-only precomputed fields before embedding in index.html
    embedded = {k: dict(v) for k, v in raw_site_data.items()}
    embedded["hangul_clean"].pop("methods", None)
    for drop_key in ("permanent_mask", "sample_frame", "sample_mask", "methods"):
        embedded["rings"].pop(drop_key, None)
    embedded["cliques"].pop("fits", None)
    site_data = json.dumps(embedded, separators=(",", ":"))
    home = (HERE / "index.html").read_text(encoding="utf-8").replace("{{SITE_DATA}}", site_data)

    search: list[list[str]] = []
    rendered_pages: dict[str, tuple[str, str, str]] = {}
    for name in ("index", *CHAPTERS):
        if name == "index":
            title = "TopNMF · interactive demo"
            content = home
            description = (
                "Real-time non-negative matrix factorization with persistent-homology "
                "regularization for characters, incomplete images, graphs, and signals."
            )
        else:
            heading, content = render_manual(name, search)
            description = f"{heading}. TopNMF documentation."
            title = f"{heading} · TopNMF"
        rendered_pages[name] = (title, description, content)

    search_js = "window.manualIndex = " + json.dumps(search, ensure_ascii=False, separators=(",", ":")) + ";\n"
    search_bytes = search_js.encode("utf-8")
    (OUT / "search-index.js").write_bytes(search_bytes)

    digests: dict[str, str] = {"search-index.js": _digest(search_bytes)}
    for filename in ("site.css", "solver.js", "mark.svg"):
        data = (HERE / filename).read_bytes()
        (OUT / filename).write_bytes(data)
        digests[filename] = _digest(data)

    site_js_text = _stamp_refs(
        (HERE / "site.js").read_text(encoding="utf-8"),
        {"search-index.js": digests["search-index.js"]},
    )
    site_js_bytes = site_js_text.encode("utf-8")
    (OUT / "site.js").write_bytes(site_js_bytes)
    digests["site.js"] = _digest(site_js_bytes)

    worker_text = _stamp_refs(
        (HERE / "worker.js").read_text(encoding="utf-8"),
        {"solver.js": digests["solver.js"]},
    )
    worker_bytes = worker_text.encode("utf-8")
    (OUT / "worker.js").write_bytes(worker_bytes)
    digests["worker.js"] = _digest(worker_bytes)

    app_text = _stamp_refs(
        (HERE / "app.js").read_text(encoding="utf-8"),
        {"worker.js": digests["worker.js"]},
    )
    app_bytes = app_text.encode("utf-8")
    (OUT / "app.js").write_bytes(app_bytes)
    digests["app.js"] = _digest(app_bytes)

    pages: dict[str, PageIndex] = {}
    for name, (title, description, content) in rendered_pages.items():
        html = (
            shell.replace("{{TITLE}}", escape(title))
            .replace("{{DESCRIPTION}}", escape(description))
            .replace("{{CONTENT}}", content)
            .replace("{{PAGE}}", name)
            .replace("{{REPO}}", REPO)
        )
        html = _stamp_refs(
            html,
            {
                "mark.svg": digests["mark.svg"],
                "site.css": digests["site.css"],
                "site.js": digests["site.js"],
                "solver.js": digests["solver.js"],
                "app.js": digests["app.js"],
            },
        )
        filename = f"{name}.html"
        (OUT / filename).write_text(html, encoding="utf-8")
        idx = PageIndex(filename)
        idx.feed(html)
        pages[filename] = idx

    html_count = check_html_links(pages)
    md_count = check_markdown_links()
    print(f"Wrote {len(pages)} pages and {len(search)} search entries to {OUT}")
    print(f"Checked {html_count} HTML links/assets and {md_count} Markdown links/anchors.")


if __name__ == "__main__":
    build()
