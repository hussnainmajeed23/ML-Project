"""
Generate Report/ML_Project_Report.pdf using reportlab from the finalized report content.
"""

import re
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

REPORT_DIR = Path(__file__).resolve().parent
PDF_PATH = REPORT_DIR / "ML_Project_Report.pdf"

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and print total page count."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber > 1:
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            # Header
            self.drawString(54, 750, "Predicting 30-Day Hospital Readmission in Diabetic Inpatients — Diabetic Readmission Prediction")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
            # Footer
            self.line(54, 45, 558, 45)
            self.drawString(54, 32, "Hussnain Majeed (70146968) & Rimsha Mazhar (70147565)")
            page_text = f"Page {self._pageNumber} of {page_count}"
            self.drawRightString(558, 32, page_text)
            self.restoreState()


def generate_pdf():
    print(f"Compiling {PDF_PATH} using reportlab...")
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=12
    )
    
    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=14
    )
    
    h1_style = ParagraphStyle(
        "DocH1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        "DocH2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#2D3748"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#2D3748"),
        alignment=4, # Justified
        spaceAfter=7
    )
    
    bullet_style = ParagraphStyle(
        "DocBullet",
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )
    
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#2D3748")
    )
    
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell_style,
        fontName="Helvetica-Bold"
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("Predicting 30-Day Hospital Readmission in Diabetic Inpatients: A Leakage-Free Comparative Machine Learning Framework", title_style))
    story.append(Paragraph("<b>Authors:</b> Hussnain Majeed (Student ID: 70146968) &amp; Rimsha Mazhar (Student ID: 70147565)<br/>"
                           "<b>Project / Group:</b> Diabetic Readmission Prediction | <b>Affiliation:</b> Department of Computer Science &amp; Health Informatics<br/>"
                           "<b>Dataset:</b> UCI Diabetes 130-US Hospitals (1999–2008), DOI: 10.24432/C5230J | <b>Date:</b> November 2026", meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E0"), spaceAfter=10))

    # Read the markdown source
    md_file = REPORT_DIR / "ML_Project_Report.md"
    with open(md_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_abstract = False
    in_table = False
    table_raw_data = []

    # Skip title lines from markdown as we rendered custom title block
    start_parsing = False

    def clean_md(text):
        t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
        t = re.sub(r'\*(.+?)\*', r'<i>\1</i>', t)
        t = re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2">\1</a>', t)
        t = t.replace("<br>", "<br/>")
        t = t.replace("$", "")
        t = t.replace("\\in", "in").replace("\\sim", "~").replace("\\text{", "").replace("}", "")
        t = t.replace("\\le", "&le;").replace("\\ge", "&ge;").replace("\\cdot", "&middot;")
        t = t.replace("\\approx", "&asymp;").replace("\\times", "&times;")
        t = t.replace("& ", "&amp; ")
        return t

    in_code_block = False
    in_math_block = False

    for line in lines:
        s = line.strip()
        if s.startswith("## Abstract"):
            start_parsing = True

        if not start_parsing:
            continue

        if s.startswith("```"):
            in_code_block = not in_code_block
            continue

        if in_code_block:
            continue

        if s.startswith("$$"):
            in_math_block = not in_math_block
            continue

        if in_math_block:
            continue

        # Check for tables
        if s.startswith("|") and s.endswith("|"):
            in_table = True
            cells = [c.strip() for c in s.split("|")[1:-1]]
            table_raw_data.append(cells)
            continue
        elif in_table:
            in_table = False
            # Render accumulated table
            if len(table_raw_data) >= 2:
                formatted_data = []
                for row_idx, r in enumerate(table_raw_data):
                    if row_idx == 1 and all(set(c).issubset({'-', ':', ' '}) for c in r):
                        continue # Skip separator line
                    row_cells = []
                    for c in r:
                        c_clean = clean_md(c)
                        style = table_cell_bold if row_idx == 0 else table_cell_style
                        row_cells.append(Paragraph(c_clean, style))
                    formatted_data.append(row_cells)

                if formatted_data:
                    num_cols = len(formatted_data[0])
                    avail_width = 504 # 612 - 108
                    col_width = avail_width / num_cols
                    t = Table(formatted_data, colWidths=[col_width]*num_cols)
                    t.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
                        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                        ('TOPPADDING', (0, 0), (-1, -1), 3),
                        ('LEFTPADDING', (0, 0), (-1, -1), 4),
                        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ]))
                    story.append(Spacer(1, 4))
                    story.append(t)
                    story.append(Spacer(1, 6))
            table_raw_data = []

        if not s:
            continue

        if s.startswith("## "):
            heading_text = clean_md(s[3:].strip())
            story.append(Paragraph(heading_text, h1_style))
        elif s.startswith("### "):
            heading_text = clean_md(s[4:].strip())
            story.append(Paragraph(heading_text, h2_style))
        elif s.startswith("---"):
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#E2E8F0"), spaceAfter=8, spaceBefore=4))
        elif s.startswith("- ") or s.startswith("* "):
            clean_text = clean_md(s[2:].strip())
            story.append(Paragraph(f"&bull; {clean_text}", bullet_style))
        elif s.startswith("[") and "]" in s and s[1].isdigit():
            clean_text = clean_md(s)
            story.append(Paragraph(clean_text, bullet_style))
        elif s.startswith("$$") or s.endswith("$$"):
            continue
        elif s.startswith("```"):
            continue
        else:
            clean_text = clean_md(s)
            story.append(Paragraph(clean_text, body_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully built: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")

if __name__ == "__main__":
    generate_pdf()
