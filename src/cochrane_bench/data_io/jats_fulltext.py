"""Pure JATS rendering for candidate screening, excluding bibliographies."""

import re
import xml.etree.ElementTree as ET

from cochrane_bench.data_io.pmc_client import extract_text, local_name


def jats_to_screening_text(xml_text: str) -> str:
    root = ET.fromstring(xml_text)
    for parent in root.iter():
        for child in list(parent):
            if local_name(child) == "ref-list":
                parent.remove(child)
    parts = []
    block_tags = {
        "sec", "app", "abstract", "p", "title", "article-title", "table-wrap",
        "fig", "list", "fn", "label", "table-wrap-foot", "boxed-text",
        "disp-quote", "def-list", "def-item", "def", "ack", "fn-group",
        "app-group", "ref-list", "body", "back", "list-item", "caption",
    }

    def render(node, depth=0):
        tag = local_name(node)
        if tag in {"sec", "app", "abstract"}:
            depth += 1
        if tag in {"title", "article-title"}:
            parts.append(f"{'#' * max(1, depth)} {extract_text(node)}")
        elif tag == "p":
            # Block elements sometimes occur inside paragraphs in JATS.
            blocks = {"table-wrap", "fig", "list"}
            if any(local_name(c) in blocks for c in node):
                if node.text and node.text.strip():
                    parts.append(node.text.strip())
                for child in node:
                    if local_name(child) in blocks:
                        render(child, depth)
                    else:
                        parts.append(extract_text(child))
                    if child.tail and child.tail.strip():
                        parts.append(child.tail.strip())
            else:
                parts.append(extract_text(node))
        elif tag in {"table-wrap", "fig"}:
            for child in node:
                if local_name(child) in {"label", "caption"}:
                    parts.append(extract_text(child))
            if tag == "table-wrap":
                for row in node.iter():
                    if local_name(row) == "tr":
                        parts.append(" | ".join(extract_text(c) for c in row if local_name(c) in {"td", "th"}))
                for child in node:
                    if local_name(child) == "table-wrap-foot":
                        parts.append(extract_text(child))
        elif tag == "list":
            lines = [f"- {extract_text(c)}" for c in node if local_name(c) == "list-item"]
            parts.append("\n".join(lines))
        elif tag in {"fn", "label"}:
            parts.append(extract_text(node))
        else:
            if not any(local_name(child) in block_tags for child in node):
                parts.append(extract_text(node))
            else:
                if node.text and node.text.strip():
                    parts.append(node.text.strip())
                for child in node:
                    render(child, depth)
                    if child.tail and child.tail.strip():
                        parts.append(child.tail.strip())

    front = next((n for n in root if local_name(n) == "front"), None)
    if front is not None:
        title = next((n for n in front.iter() if local_name(n) == "article-title"), None)
        if title is not None:
            render(title)
        for node in front.iter():
            if local_name(node) == "abstract":
                render(node)
    for tag in ("body", "back"):
        node = next((n for n in root if local_name(n) == tag), None)
        if node is not None:
            render(node)
    return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", "\n\n".join(p for p in parts if p)).strip()
