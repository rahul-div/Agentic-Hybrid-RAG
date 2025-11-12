#!/usr/bin/env python3
"""
Hierarchical, section-aware preprocessor
- Converts various file types to Markdown (MarkItDown with Docling fallback)
- Builds a numbered Table of Contents (1, 1.1, 1.1.1, ...)
- Creates folders/subfolders per heading and writes index.md at each level
- Emits TOC.md and manifest.json for downstream vector indexing

Usage:
  python hierarchical_markdown_prep.py /path/to/input.{pdf,docx,md,txt,...} \
    --out ./out_dir --prefer auto --max-title-len 60 --max-level 6 --clean
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# -------------------------------
# Conversion to Markdown
# -------------------------------


def convert_to_markdown(input_path: Path, prefer: str = "auto") -> str:
    """
    Convert an input document to Markdown.
    Priority:
      - if .md, read as-is
      - prefer='markitdown' -> try MarkItDown, fallback Docling
      - prefer='docling'    -> try Docling, fallback MarkItDown
      - prefer='auto'       -> try MarkItDown first, then Docling
    """
    if input_path.suffix.lower() == ".md":
        return input_path.read_text(encoding="utf-8", errors="ignore")

    tries = []
    if prefer == "markitdown":
        tries = ["markitdown", "docling"]
    elif prefer == "docling":
        tries = ["docling", "markitdown"]
    else:
        tries = ["markitdown", "docling"]

    last_err = None
    for which in tries:
        try:
            if which == "markitdown":
                # Official API: from markitdown import MarkItDown; MarkItDown().convert(...).text_content
                # Ref: https://github.com/microsoft/markitdown (README Python section)
                from markitdown import MarkItDown  # type: ignore

                md = MarkItDown()
                result = md.convert(str(input_path))
                text = getattr(result, "text_content", None)
                if not text:
                    raise RuntimeError("MarkItDown returned empty content")
                return text
            else:
                # Docling simple conversion pattern:
                # result = DocumentConverter().convert(path); result.document.export_to_markdown()
                # Docs: https://docs.docling.ai/latest/code_samples/simple_conversion/
                from docling.document_converter import DocumentConverter  # type: ignore

                converter = DocumentConverter()
                result = converter.convert(str(input_path))
                doc = getattr(result, "document", None)
                if doc is None:
                    raise RuntimeError("Docling returned no document")
                # export_to_markdown() per docs
                text = doc.export_to_markdown()
                if not text:
                    raise RuntimeError("Docling returned empty markdown")
                return text
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(
        f"Failed to convert {input_path} to Markdown via MarkItDown or Docling. "
        f"Last error: {last_err}"
    )


# -------------------------------
# Markdown -> heading tree
# -------------------------------

_HEADING_RE = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>.+?)\s*#*\s*$")


def normalize_setext_to_atx(md: str) -> str:
    """Convert Setext headings (underlines === / ---) to ATX (# / ##) for easier parsing."""
    lines = md.splitlines(keepends=False)
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if i + 1 < len(lines):
            nxt = lines[i + 1].rstrip()
            if re.fullmatch(r"=+\s*", nxt):
                out.append("# " + line.strip())
                i += 2
                continue
            if re.fullmatch(r"-+\s*", nxt):
                out.append("## " + line.strip())
                i += 2
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


def fix_markdown_structure(md: str) -> str:
    """
    Fix common PDF-to-Markdown conversion issues:
    1. Convert incorrectly parsed numbered list items back to proper list format
    2. Handle framework items that should be part of parent sections
    3. Preserve legitimate headings
    """
    lines = md.splitlines()
    fixed_lines = []
    i = 0
    in_golden_set = False
    in_framework_list = False

    while i < len(lines):
        line = lines[i].strip()

        # Track if we're in the GOLDEN SET section
        if "## WHAT? : GOLDEN SET" in line:
            in_golden_set = True
            fixed_lines.append(lines[i])
            i += 1
            continue

        # Track if we encounter another major section, exit GOLDEN SET
        if (
            in_golden_set
            and line.startswith("## ")
            and not re.match(r"^## \d+\.", line)
        ):
            in_golden_set = False

        # Track framework sections
        if "Framework" in line and line.startswith("## Framework"):
            in_framework_list = True
            # Convert to proper list item instead of heading
            framework_text = line.replace("## Framework", "Framework")
            fixed_lines.append(framework_text)
            i += 1
            continue

        # Stop framework list when we hit a real section
        if in_framework_list and line.startswith("## ") and "Framework" not in line:
            in_framework_list = False

        # Fix numbered items in GOLDEN SET (3, 4, 5, 6, 7)
        if in_golden_set and re.match(r"^## (\d+)\.\s+(.+)", line):
            match = re.match(r"^## (\d+)\.\s+(.+)", line)
            if match:
                num, title = match.groups()
                # Convert to proper numbered list item
                fixed_lines.append(f"{num}. {title}")
                i += 1
                continue

        # Fix framework items that shouldn't be headings
        if in_framework_list and line.startswith("Framework"):
            fixed_lines.append(line)
            i += 1
            continue

        # Keep regular lines as-is
        fixed_lines.append(lines[i])
        i += 1

    return "\n".join(fixed_lines)


@dataclass
class HeadingNode:
    level: int
    title: str
    number: str = ""
    slug: str = ""
    start_line: int = 0
    end_line: int = 0  # exclusive
    children: List["HeadingNode"] = field(default_factory=list)
    parent: Optional["HeadingNode"] = None
    rel_dir: Optional[Path] = None  # set when writing


def slugify(s: str, max_len: int = 60) -> str:
    # Remove Markdown link syntax, code ticks, etc.
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Replace non-word with hyphen
    s = re.sub(r"[^\w\-]+", "-", s, flags=re.UNICODE).strip("-")
    if not s:
        s = "section"
    if len(s) > max_len:
        s = s[:max_len].rstrip("-")
    return s


def parse_headings(md: str) -> List[HeadingNode]:
    """Return ordered headings with levels, titles, and line ranges."""
    # First fix markdown structure issues from PDF conversion
    md_fixed = fix_markdown_structure(md)
    # Then normalize setext to ATX
    md_norm = normalize_setext_to_atx(md_fixed)
    lines = md_norm.splitlines(keepends=True)

    # Collect candidate headings with approximate line positions
    raw_heads = []
    for idx, line in enumerate(lines):
        line_clean = line.strip("\n")
        m = _HEADING_RE.match(line_clean)
        if m:
            level = len(m.group("marks"))
            title = m.group("title").strip()

            # Additional filtering for false positives
            # Skip lines that are clearly not section headings
            if (
                re.match(r"^\d+\.\s+", title)  # numbered list items
                or title.lower().startswith("framework ")
                and not title.upper().startswith(
                    "FRAMEWORK"
                )  # lowercase framework items
                or len(title.split()) > 10
            ):  # very long titles are likely content, not headings
                continue

            raw_heads.append((idx, level, title))

    # If no headings, create a synthetic level-1 heading covering all content
    if not raw_heads:
        root = HeadingNode(level=1, title="Document", start_line=0, end_line=len(lines))
        return [root]

    # Fix levels if doc starts at level > 1 (normalize so smallest is 1)
    min_level = min(lv for _, lv, _ in raw_heads)
    shift = min_level - 1 if min_level > 1 else 0

    heads: List[HeadingNode] = []
    for i, (line_idx, level, title) in enumerate(raw_heads):
        node = HeadingNode(level=level - shift, title=title, start_line=line_idx + 1)
        # end_line = just before the next heading
        next_line = raw_heads[i + 1][0] if i + 1 < len(raw_heads) else len(lines)
        node.end_line = next_line
        heads.append(node)

    return heads


def build_tree(heads: List[HeadingNode]) -> HeadingNode:
    """Build a tree from the flat heading list."""
    # Synthetic root level 0
    root = HeadingNode(level=0, title="ROOT", start_line=0, end_line=0)
    stack = [root]
    counters = [0] * 7  # support up to 6

    for h in heads:
        # find parent at lower level
        while stack and stack[-1].level >= h.level:
            stack.pop()
        parent = stack[-1]
        parent.children.append(h)
        h.parent = parent
        stack.append(h)

        # numbering
        counters[h.level] += 1
        # reset deeper counters
        for lv in range(h.level + 1, 7):
            counters[lv] = 0
        h.number = ".".join(str(counters[lv]) for lv in range(1, h.level + 1))
        h.slug = slugify(h.title)

    return root


def section_text(md: str, node: HeadingNode) -> str:
    """Extract the text lines between node.start_line and node.end_line."""
    # Use the same preprocessing as in parse_headings
    md_fixed = fix_markdown_structure(md)
    md_norm = normalize_setext_to_atx(md_fixed)
    lines = md_norm.splitlines(keepends=True)
    body = "".join(lines[node.start_line : node.end_line]).lstrip("\n")
    header = f"{'#' * node.level} {node.number} {node.title}".rstrip()
    return header + "\n\n" + body


# -------------------------------
# Writing folders/files
# -------------------------------


def write_hierarchy(
    md: str,
    root: HeadingNode,
    out_dir: Path,
    max_level: int = 6,
    max_title_len: int = 60,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"document_root": str(out_dir), "sections": []}

    def walk(node: HeadingNode, base: Path):
        for child in node.children:
            if child.level > max_level:
                continue
            # Directory name: "1.2 Title-Slug"
            folder_name = f"{child.number} {slugify(child.title, max_title_len)}"
            sec_dir = base / folder_name
            sec_dir.mkdir(parents=True, exist_ok=True)
            child.rel_dir = sec_dir.relative_to(out_dir)

            # Write index.md with the section content (header + section body)
            content = section_text(md, child)
            (sec_dir / "index.md").write_text(content, encoding="utf-8")

            # Per-section metadata
            (sec_dir / "section_meta.json").write_text(
                json.dumps(
                    {
                        "number": child.number,
                        "title": child.title,
                        "level": child.level,
                        "dir": str(child.rel_dir),
                        "start_line": child.start_line,
                        "end_line": child.end_line,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            manifest["sections"].append(
                {
                    "number": child.number,
                    "title": child.title,
                    "level": child.level,
                    "rel_dir": str(child.rel_dir),
                    "index_md": str((sec_dir / "index.md").relative_to(out_dir)),
                }
            )

            # Recurse
            walk(child, sec_dir)

    walk(root, out_dir)

    # Write manifest and TOC.md
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (out_dir / "TOC.md").write_text(render_toc(root), encoding="utf-8")


def render_toc(root: HeadingNode) -> str:
    """Render a nested Markdown TOC based on the heading tree."""
    lines: List[str] = ["# Table of Contents\n"]

    def walk(node: HeadingNode):
        for ch in node.children:
            # link: dir/index.md (relative)
            if ch.rel_dir:
                link = f"{ch.rel_dir.as_posix()}/index.md"
            else:
                link = "#"
            lines.append(
                f"{'  ' * (ch.level - 1)}- **{ch.number}** [{ch.title}]({link})"
            )
            walk(ch)

    walk(root)
    return "\n".join(lines) + "\n"


# -------------------------------
# CLI
# -------------------------------


def main():
    ap = argparse.ArgumentParser(
        description="Build hierarchical folders from a document's headings"
    )
    ap.add_argument(
        "input", type=str, help="Path to input file (.md, .pdf, .docx, .txt, ...)"
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory (default: ./<input_stem>_hierarchy)",
    )
    ap.add_argument(
        "--prefer",
        choices=["auto", "markitdown", "docling"],
        default="auto",
        help="Preferred converter",
    )
    ap.add_argument(
        "--max-level",
        type=int,
        default=6,
        help="Max heading level to materialize into folders",
    )
    ap.add_argument(
        "--max-title-len",
        type=int,
        default=60,
        help="Max characters in folder title slug",
    )
    ap.add_argument(
        "--clean",
        action="store_true",
        help="Delete output dir if it exists before writing",
    )

    args = ap.parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = (
        Path(args.out) if args.out else Path.cwd() / f"{input_path.stem}_hierarchy"
    )
    if args.clean and out_dir.exists():
        import shutil

        shutil.rmtree(out_dir, ignore_errors=True)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Convert to Markdown
    md = convert_to_markdown(input_path, prefer=args.prefer)
    (out_dir / "converted.md").write_text(md, encoding="utf-8")

    # 1.5) Fix markdown structure and save for inspection
    md_fixed = fix_markdown_structure(md)
    (out_dir / "converted_fixed.md").write_text(md_fixed, encoding="utf-8")

    # 2) Parse headings -> tree
    heads = parse_headings(md)
    root = build_tree(heads)

    # 3) Write folders/files
    write_hierarchy(
        md, root, out_dir, max_level=args.max_level, max_title_len=args.max_title_len
    )

    print(f"✅ Done. Root: {out_dir}")
    print(f"   • TOC: {out_dir / 'TOC.md'}")
    print(f"   • Manifest: {out_dir / 'manifest.json'}")
    print(f"   • Full Markdown: {out_dir / 'converted.md'}")


if __name__ == "__main__":
    main()
