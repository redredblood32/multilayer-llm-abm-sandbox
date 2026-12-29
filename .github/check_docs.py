"""Check citation fields and Markdown links in the tracked distribution."""
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml
from markdown_it import MarkdownIt


def check_citation():
    data = yaml.safe_load(Path("CITATION.cff").read_text(encoding="utf-8"))
    if data.get("cff-version") != "1.2.0" or data.get("type") != "software":
        raise SystemExit("Expected software metadata in CFF 1.2.0 format.")
    for key in ("message", "title", "authors", "repository-code"):
        if not data.get(key):
            raise SystemExit(f"Missing citation field {key}")
    for author in data["authors"]:
        if not (author.get("name") or author.get("family-names")):
            raise SystemExit("Missing author name in CITATION.cff.")
        if "orcid" in author and not re.fullmatch(
            r"https://orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", author["orcid"]
        ):
            raise SystemExit("Invalid ORCID format in CITATION.cff.")


def check_links():
    markdown = MarkdownIt().enable("table")
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    tracked = {Path(name).resolve() for name in files if name}
    anchors = {}
    links = []
    for doc in sorted(tracked):
        if doc.suffix.lower() != ".md":
            continue
        anchors[doc] = set()
        tokens = markdown.parse(doc.read_text(encoding="utf-8"))
        for i, token in enumerate(tokens):
            if token.type != "inline":
                continue
            if tokens[i - 1].type == "heading_open":
                slug = re.sub(r"[^\w -]", "", token.content.lower()).replace(" ", "-")
                anchors[doc].add(slug)
            for child in token.children:
                if child.type not in ("image", "link_open"):
                    continue
                url = urlsplit(child.attrGet("src" if child.type == "image" else "href"))
                if not url.scheme and not url.netloc:
                    target = (doc.parent / unquote(url.path)).resolve() if url.path else doc
                    links.append((doc, token.map[0] + 1, target, unquote(url.fragment)))

    errors = set()
    for doc, line, target, fragment in links:
        if target not in tracked or (fragment and target in anchors and fragment not in anchors[target]):
            errors.add(f"{doc.relative_to(Path.cwd())}:{line} has a broken local link.")
    if errors:
        raise SystemExit("\n".join(sorted(errors)))
    print(f"Checked {len(links)} local links in {len(anchors)} Markdown files.")


if __name__ == "__main__":
    check_citation()
    check_links()
