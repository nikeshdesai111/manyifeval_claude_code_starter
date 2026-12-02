"""Parse the results page into blocks (headings, text boxes, notes, tables and their rows, figures, details) with
source offsets, so that a placement audit can be attached to each one. Standard library only.

Usage: python outline.py [page.html]  -> writes outline.json and outline.txt next to this file."""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "page" / "index.html"
VOID = {"br", "img", "meta", "link", "hr", "input", "col", "source", "wbr"}


class Node:
    def __init__(self, tag, attrs, start, parent):
        self.tag, self.attrs, self.start, self.parent = tag, dict(attrs), start, parent
        self.children, self.items, self.end, self.open_end = [], [], None, None

    @property
    def cls(self):
        return self.attrs.get("class", "") or ""

    def alltext(self):
        """Text in document order (data and child elements interleaved as in the source)."""
        out = [x if isinstance(x, str) else x.alltext() for x in self.items]
        return " ".join(t for t in out if t)


class P(HTMLParser):
    def __init__(self, src):
        super().__init__(convert_charrefs=True)
        self.src = src
        self.lines = [0]
        for m in re.finditer("\n", src):
            self.lines.append(m.end())
        self.root = Node("root", [], 0, None)
        self.cur = self.root

    def off(self):
        l, c = self.getpos()
        return self.lines[l - 1] + c

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs, self.off(), self.cur)
        n.open_end = n.start + len(self.get_starttag_text())
        self.cur.children.append(n)
        self.cur.items.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_endtag(self, tag):
        x = self.cur
        while x is not self.root and x.tag != tag:
            x = x.parent
        if x is self.root:
            return
        x.end = self.off() + len(f"</{tag}>")
        self.cur = x.parent

    def handle_data(self, d):
        if self.cur.tag not in ("style", "script"):
            self.cur.items.append(d)


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def blocks(src):
    p = P(src)
    p.feed(src)
    out = []
    section = [None]

    def visit(n):
        if n.tag == "section":
            section[0] = n.attrs.get("id")
        kind = None
        if n.tag in ("h2", "h3"):
            kind = n.tag
        elif n.tag == "div" and re.search(r"\b(say|fv|pendbox|hero|stats)\b", n.cls):
            kind = re.search(r"\b(say|fv|pendbox|hero|stats)\b", n.cls).group(1)
        elif n.tag == "div" and "keylabel" in n.cls:
            kind = "label"
        elif n.tag == "p":
            kind = "note" if "note" in n.cls else "p"
        elif n.tag in ("ul", "ol") and section[0]:
            kind = "list"
        elif n.tag == "table":
            kind = "table"
        elif n.tag == "figure":
            kind = "figure"
        elif n.tag == "summary":
            kind = "summary"
        if kind and section[0]:
            b = {"id": f"B{len(out) + 1:03d}", "kind": kind, "section": section[0], "start": n.start,
                 "open_end": n.open_end, "end": n.end, "text": clean(n.alltext())}
            if kind == "figure":
                img = next((c for c in n.children if c.tag == "img"), None)
                b["src"] = img.attrs.get("src") if img else None
            if kind == "table":
                rows = []
                for tr in iter_tag(n, "tr"):
                    cells = [c for c in tr.children if c.tag in ("td", "th")]
                    if not cells:
                        continue
                    rows.append({"id": f"{b['id']}r{len(rows):02d}", "header": cells[0].tag == "th",
                                 "first_open_end": cells[0].open_end, "cells": [clean(c.alltext()) for c in cells]})
                b["rows"] = rows
            out.append(b)
            if kind in ("table", "figure", "say", "fv", "note", "p", "h2", "h3", "label", "summary", "list", "hero", "stats"):
                return
        for c in n.children:
            visit(c)

    visit(p.root)
    return out


def iter_tag(n, tag):
    for c in n.children:
        if c.tag == tag:
            yield c
        yield from iter_tag(c, tag)


if __name__ == "__main__":
    src = PAGE.read_text()
    B = blocks(src)
    (HERE / "outline.json").write_text(json.dumps(B, ensure_ascii=False, indent=0))
    with open(HERE / "outline.txt", "w") as f:
        for b in B:
            f.write(f"\n[{b['id']}] {b['section']} {b['kind'].upper()}" + (f" {b.get('src')}" if b.get("src") else "") + "\n")
            if b["kind"] == "table":
                for r in b["rows"]:
                    f.write(f"  {r['id']}: " + " | ".join(r["cells"])[:420] + "\n")
            else:
                f.write("  " + b["text"][:1400] + "\n")
    print(len(B), "blocks;", sum(len(b.get("rows", [])) for b in B), "rows")
