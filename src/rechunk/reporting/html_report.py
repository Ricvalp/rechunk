"""Publish the written research results with portable links to local evidence."""

import html
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import markdown


STYLE = """
:root{color-scheme:light}body{margin:0;background:#fafbf7;color:#18303b;font:16px/1.65 system-ui,sans-serif}
main{max-width:74rem;margin:0 auto;padding:2rem clamp(1rem,4vw,4rem) 5rem}h1,h2,h3{font-family:Georgia,serif;line-height:1.18}
h1{font-size:clamp(2rem,5vw,3.4rem);margin:.65em 0}h2{font-size:1.65rem;border-top:1px solid #c8d3cc;padding-top:1.05rem;margin-top:1.8rem}
a{color:#075a78;text-underline-offset:.15em}p,li{max-width:88ch}table{border-collapse:collapse;display:block;overflow-x:auto}
th,td{padding:.45em .8em;border-bottom:1px solid #c9d6d1;text-align:left;font-variant-numeric:tabular-nums}
th{background:#eaf0ec}pre{overflow:auto;padding:1rem;background:#edf2f0}code{overflow-wrap:anywhere}
nav{font-size: .9rem}img,video{max-width:100%;height:auto}
"""


def publish_html(dst, root):
    """Resolve links relative to each original Markdown file prior to relocation."""
    root = Path(root).resolve()
    dst = Path(dst).resolve()
    gallery = root / "reports"
    pages = {
        dst / "WORLD_MODEL_AND_LABEL_REPORT.md": gallery / "world-model-and-labels.html",
        dst / "POLICY_COMPARISON_REPORT.md": gallery / "policy-comparison.html",
    }
    for fname in (
        "DATASET_CARD.md",
        "IMPLEMENTATION_NOTES.md",
        "docs/POLICIES.md",
        "docs/TEACHER_SCREEN.md",
        "docs/WORLD_MODELS.md",
        "docs/TOY_STOPPING.md",
        "docs/CONTACT_TIMING.md",
        "docs/COMPUTE.md",
        "docs/CONFIRMATION_SELECTION.md",
    ):
        origin = dst / fname
        if origin.exists():
            pages[origin] = gallery / "context" / (origin.stem.lower() + ".html")
    for source, path in pages.items():
        text = source.read_text()

        def relocate(m):
            label, url = m.group(1), m.group(2)
            uri = urlsplit(url)
            if uri.scheme or url.startswith(("#", "/")):
                return m.group()
            target = (source.parent / uri.path).resolve()
            target = pages.get(target, target)
            return (
                f"[{label}]({os.path.relpath(target, path.parent)}"
                + ("#" + uri.fragment if uri.fragment else "")
                + ")"
            )

        text = re.sub(r"\[([^\]]+)\]\(([^\s)]+)\)", relocate, text)
        body = markdown.markdown(text, extensions=["tables", "fenced_code"])
        path.parent.mkdir(parents=True, exist_ok=True)
        title = html.escape(text.splitlines()[0].lstrip("# ").strip())
        nav = os.path.relpath(gallery / "index.html", path.parent)
        path.write_text(
            f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style><main><nav><a href="{nav}">Experiment index</a></nav>{body}</main></html>'
        )
    return pages
