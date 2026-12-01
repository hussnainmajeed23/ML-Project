"""Rebuild editable Markdown/HTML companions from the supplied final PDF."""
from __future__ import annotations

from html import escape
from pathlib import Path
import re
import sys

import pdfplumber


pdf_path = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)


def clean_cell(value: object) -> str:
    text = " " if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", r"\|").replace("�", "–")


def markdown_table(rows: list[list[object]]) -> str:
    cleaned = [[clean_cell(cell) for cell in row] for row in rows]
    if not cleaned:
        return ""
    width = max(map(len, cleaned))
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    head = cleaned[0]
    body = cleaned[1:]
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * width) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(out)


def normalize_pdf_text(text: str) -> str:
    text = text.replace("�", "–")
    text = text.replace("\u00ad", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def format_block(text: str) -> str:
    text = normalize_pdf_text(text)
    if not text:
        return ""
    if text.lower() == "abstract":
        return "## Abstract"
    if text.lower() == "references":
        return "## References"
    if text.lower().startswith("keywords:"):
        return "**" + text + "**"
    if text.lower().startswith("predicting 30-day hospital readmission in diabetic inpatients:"):
        return "# " + text
    if text.lower().startswith("predicting 30-day hospital readmission in"):
        return "# Predicting 30-Day Hospital Readmission in Diabetic Inpatients: A Leakage-Free Comparative Machine Learning Framework"
    if text.lower().startswith("diabetic inpatients: a leakage-free comparative machine learning framework"):
        return ""
    if text.lower() == "machine learning project":
        return "**Machine Learning Project**"
    numbered_heading = re.match(r"^(\d+(?:\.\d+)+|\d+)\.?\s+([A-Z].+)$", text)
    if numbered_heading and ":" not in numbered_heading.group(2) and len(text) < 110 and not text.endswith("."):
        number = numbered_heading.group(1)
        depth = number.rstrip(".").count(".") + 2
        return f"{'#' * min(depth, 5)} {text}"
    if re.match(r"^(?:Table|Figure)\s+\d", text, re.I):
        return f"**{text}**"
    if re.match(r"^(?:Key findings|Clinical implications):$", text, re.I):
        return f"**{text[:-1]}**"
    list_item = re.match(r"^(\d+|[a-z])\.\s+(.+)$", text)
    if list_item:
        return f"{list_item.group(1)}. {list_item.group(2)}"
    return text


def table_header(rows: list[list[object]]) -> tuple[str, ...]:
    if not rows:
        return ()
    return tuple(clean_cell(c).lower() for c in rows[0])


def is_real_table(rows: list[list[object]]) -> bool:
    populated = [sum(bool(clean_cell(cell)) for cell in row) for row in rows]
    return len(rows) >= 2 and sum(count >= 2 for count in populated) >= 2


pages_out: list[str] = []
last_table_header: tuple[str, ...] = ()
last_table_caption = ""
running_title = "predicting 30-day hospital readmission in diabetic inpatients: a leakage-free comparative machine learning framework"

with pdfplumber.open(pdf_path) as pdf:
    for page_number, page in enumerate(pdf.pages, 1):
        tables = [table for table in page.find_tables() if is_real_table(table.extract() or [])]
        events: list[tuple[float, str, object]] = []
        table_boxes = [table.bbox for table in tables]
        for line in page.extract_text_lines() or []:
            raw = line.get("text", "").strip()
            if not raw:
                continue
            folded = re.sub(r"\s+", " ", raw).strip().lower()
            top = float(line.get("top", 0))
            bottom = float(line.get("bottom", top))
            if folded == running_title or re.fullmatch(r"page\s+\d+\s+of\s+\d+", folded):
                continue
            if re.fullmatch(r"\d+\s*/\s*\d+", folded):
                continue
            if top < 30 or bottom > 775:
                continue
            center = (top + bottom) / 2
            if any(box[1] <= center <= box[3] for box in table_boxes):
                continue
            events.append((top, "line", line))
        for table in tables:
            events.append((float(table.bbox[1]), "table", table))
        events.sort(key=lambda event: event[0])

        blocks: list[str] = []
        paragraph_lines: list[str] = []
        paragraph_bottom: float | None = None

        def flush_paragraph() -> None:
            nonlocal_placeholder = None
            if not paragraph_lines:
                return
            joined = " ".join(paragraph_lines)
            joined = re.sub(r"-\s+(?=[a-z])", "", joined)
            joined = re.sub(r"(?<=[a-z])\s+-\s+(?=[a-z])", "-", joined)
            if joined.startswith("Predicting 30-Day Hospital Readmission in "):
                joined = joined.replace(" in  Diabetic", " in Diabetic")
            rendered = format_block(joined)
            if rendered:
                blocks.append(rendered)
                if re.match(r"^\*\*Table\s+\d", rendered, re.I):
                    nonlocal_placeholder = rendered.strip("*")
                    globals()["last_table_caption"] = nonlocal_placeholder
            paragraph_lines.clear()

        for top, event_type, item in events:
            if event_type == "line":
                line = item
                raw = normalize_pdf_text(str(line.get("text", "")))
                line_top = float(line.get("top", top))
                line_bottom = float(line.get("bottom", line_top))
                numbered_heading = re.match(r"^(\d+(?:\.\d+)+|\d+)\.?\s+([A-Z].+)$", raw)
                starts_heading = (
                    bool(numbered_heading and ":" not in numbered_heading.group(2)
                         and len(raw) < 110 and not raw.endswith("."))
                    or raw.lower() in {"abstract", "references"}
                    or raw.lower().startswith("keywords:")
                    or raw.lower().startswith("predicting 30-day hospital readmission")
                    or raw.lower() == "machine learning project"
                )
                if paragraph_lines and paragraph_bottom is not None:
                    gap = line_top - paragraph_bottom
                    if gap > 10 or starts_heading:
                        flush_paragraph()
                paragraph_lines.append(raw)
                paragraph_bottom = line_bottom
                if starts_heading:
                    flush_paragraph()
                    paragraph_bottom = None
            else:
                flush_paragraph()
                table = item
                rows = table.extract() or []
                if not rows:
                    continue
                header = table_header(rows)
                if last_table_header and header == last_table_header:
                    label = f"**{last_table_caption or 'Table'} (continued)**"
                    blocks.append(label)
                rendered = markdown_table(rows)
                if rendered:
                    blocks.append(rendered)
                    last_table_header = header
        flush_paragraph()
        if blocks:
            pages_out.extend(blocks)

markdown_text = "\n\n".join(pages_out).strip() + "\n"
(output_dir / "ML_Project_Report.md").write_text(markdown_text, encoding="utf-8")
print(f"Wrote Markdown: {output_dir / 'ML_Project_Report.md'} ({len(markdown_text.split())} words)")
