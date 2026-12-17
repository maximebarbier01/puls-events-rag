"""
Générer le rapport Word (.docx) à partir du Markdown, en partant du template OpenClassrooms
(styles de titres et mise en page du template conservés).

Dépendance hors projet (pas dans pyproject) : python-docx.
    python -m venv /tmp/rapport && /tmp/rapport/bin/pip install python-docx
    /tmp/rapport/bin/python docs/v2/build_rapport_docx.py "<template.docx>" [sortie.docx]

Markdown pris en charge (celui du rapport) : titres #/##/###, paragraphes, listes à puces et
numérotées, tableaux, images, citations (>), gras, code en ligne, liens, règles horizontales.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "rapport_conduite_projet.md"
DEFAULT_OUT = HERE / "Barbier_Maxime_rapport_conduite_projet.docx"
TEAL = RGBColor(0x0F, 0x76, 0x6E)
GREY = RGBColor(0x47, 0x55, 0x69)
IMAGE_WIDTH = Cm(16)

INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|<https?://[^>]+>)")


def add_inline(paragraph, text: str, size: Pt | None = None, color: RGBColor | None = None):
    """Ajouter du texte Markdown en ligne (gras, code, liens) à un paragraphe."""
    for part in INLINE.split(text):
        if not part:
            continue
        bold = code = False
        if part.startswith("**") and part.endswith("**"):
            part, bold = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, code = part[1:-1], True
        elif part.startswith("<http") and part.endswith(">"):
            part = part[1:-1]
        elif re.fullmatch(r"\[[^\]]+\]\([^)]+\)", part):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part).groups()
            # Liens relatifs du dépôt : on garde le texte (souvent un chemin de fichier).
            part = label if not url.startswith("http") else f"{label} ({url})"
            code = label.startswith("`")
            part = part.strip("`")
        run = paragraph.add_run(part)
        run.bold = bold or None
        if code:
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif size:
            run.font.size = size
        if color:
            run.font.color.rgb = color
    return paragraph


def set_cell_borders(table) -> None:
    """Bordures fines sur tout le tableau (le template n'a pas de style de tableau)."""
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "CBD5E1")
        borders.append(el)
    table._tbl.tblPr.append(borders)


def shade(cell, hex_color: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def add_table(doc, rows: list[list[str]]) -> None:
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=len(rows), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_borders(table)
    for i, row in enumerate([header] + body):
        for j, value in enumerate(row[: len(header)]):
            cell = table.cell(i, j)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            add_inline(paragraph, value, size=Pt(8.5))
            if i == 0:
                shade(cell, "0F766E")
                for run in paragraph.runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    doc.add_paragraph()


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def round_page_margins(doc) -> None:
    """Le template (export Google Docs) écrit des marges décimales (« 1440.0000000000002 »),
    refusées par python-docx et non conformes au format Word : on les arrondit."""
    for pg_mar in doc.element.body.iter(qn("w:pgMar")):
        for name, value in list(pg_mar.attrib.items()):
            try:
                pg_mar.set(name, str(round(float(value))))
            except ValueError:
                pass


def clear_body(doc) -> None:
    """Retirer le contenu du template (consignes) en gardant la mise en page (sectPr)."""
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def convert(markdown: str, doc) -> None:
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line == "---":
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            if level == 1:
                p = doc.add_paragraph(style="Title")
                add_inline(p, text)
            else:
                doc.add_paragraph(text, style=f"Heading {level - 1}")
            i += 1
        elif line.startswith("!["):
            path = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line).group(1)
            doc.add_picture(str(HERE / path), width=IMAGE_WIDTH)
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s:|-]+\|$", lines[i].strip()):
                    rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows)
        elif line.startswith(">"):
            text = []
            while i < len(lines) and lines[i].startswith(">"):
                text.append(lines[i].lstrip("> ").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            add_inline(p, " ".join(text), color=GREY)
        elif re.match(r"^(- |\d+\. )", line):
            while i < len(lines) and re.match(r"^(- |\d+\. |  +\S)", lines[i]):
                item = lines[i]
                if item.startswith("  "):  # suite d'un élément de liste sur plusieurs lignes
                    add_inline(p, " " + item.strip())
                else:
                    marker, text = re.match(r"^(- |\d+\. )(.*)", item).groups()
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Cm(0.8)
                    p.paragraph_format.first_line_indent = Cm(-0.5)
                    p.paragraph_format.space_after = Pt(2)
                    p.add_run("•  " if marker == "- " else marker)
                    add_inline(p, text)
                i += 1
        else:
            text = [line.strip()]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r"^(#|\||>|!\[|- |\d+\. |---)", lines[i])
            ):
                text.append(lines[i].strip())
                i += 1
            add_inline(doc.add_paragraph(), " ".join(text))


def main() -> None:
    template = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    doc = Document(str(template))
    round_page_margins(doc)
    clear_body(doc)
    convert(SOURCE.read_text(encoding="utf-8"), doc)
    for level in (1, 2):
        for run_style in [doc.styles[f"Heading {level}"]]:
            run_style.font.color.rgb = TEAL
    doc.save(str(out))
    print(f"Rapport Word écrit : {out}")


if __name__ == "__main__":
    main()
