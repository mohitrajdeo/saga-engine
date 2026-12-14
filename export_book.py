"""Export generated chapters from D:\\COURSE\\novel\\chapters into a combined Markdown or EPUB."""

from __future__ import annotations

import argparse
import html
import re
import zipfile
from pathlib import Path

from config import CHAPTERS_DIR, NOVEL_DIR


def _chapter_num(path: Path) -> int | None:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def sorted_chapters() -> list[Path]:
    files = [p for p in CHAPTERS_DIR.glob("ch_*.md") if _chapter_num(p) is not None]
    return sorted(files, key=lambda p: _chapter_num(p) or 0)


def export_markdown(out_path: Path, start: int = 1, end: int | None = None) -> None:
    chapters = [
        p for p in sorted_chapters()
        if (_chapter_num(p) or 0) >= start
        and (end is None or (_chapter_num(p) or 0) <= end)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in chapters:
            f.write(p.read_text(encoding="utf-8").strip() + "\n\n---\n\n")
    print(f"Exported {len(chapters)} chapters -> {out_path}")


def export_epub(out_path: Path, title: str = "Multiverse Novel", start: int = 1, end: int | None = None) -> None:
    chapters = [
        p for p in sorted_chapters()
        if (_chapter_num(p) or 0) >= start
        and (end is None or (_chapter_num(p) or 0) <= end)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        manifest_items = []
        spine_items = []
        for idx, p in enumerate(chapters, start=1):
            raw = p.read_text(encoding="utf-8").strip()
            lines = raw.splitlines()
            ch_title = lines[0].lstrip("# ").strip() if lines else p.stem
            body_html = "".join(f"<p>{html.escape(line)}</p>" for line in lines[1:] if line.strip())
            xhtml = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>'
                f"{html.escape(ch_title)}</title></head><body>"
                f"<h1>{html.escape(ch_title)}</h1>{body_html}</body></html>"
            )
            fname = f"ch_{idx:04d}.xhtml"
            zf.writestr(f"OEBPS/{fname}", xhtml)
            manifest_items.append(f'<item id="c{idx}" href="{fname}" media-type="application/xhtml+xml"/>')
            spine_items.append(f'<itemref idref="c{idx}"/>')

        opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="uid">urn:uuid:master-of-time-novel</dc:identifier>'
            f'<dc:title>{html.escape(title)}</dc:title>'
            '<dc:language>en</dc:language></metadata>'
            f'<manifest>{"".join(manifest_items)}</manifest>'
            f'<spine>{"".join(spine_items)}</spine></package>'
        )
        zf.writestr("OEBPS/content.opf", opf)
    print(f"Exported {len(chapters)} chapters -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export chapters to Markdown or EPUB")
    parser.add_argument("--format", choices=["md", "epub"], default="epub")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--title", default="Multiverse Continuation")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()

    out = args.out or (NOVEL_DIR / f"compiled_book.{args.format}")
    if args.format == "md":
        export_markdown(out, start=args.start, end=args.end)
    else:
        export_epub(out, title=args.title, start=args.start, end=args.end)


if __name__ == "__main__":
    main()
