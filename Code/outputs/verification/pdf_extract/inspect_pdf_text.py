from pathlib import Path
import re
import sys

from pypdf import PdfReader

pdf_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
reader = PdfReader(pdf_path)
pages = [(page.extract_text() or "") for page in reader.pages]
output_path.write_text(
    "\n\n".join(f"===== PAGE {i} =====\n{text}" for i, text in enumerate(pages, 1)),
    encoding="utf-8",
)
heading = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+.{2,}|abstract|keywords|introduction|"
    r"conclusion|references|acknowledg(?:e)?ments|appendix(?:\s+.{1,})?|"
    r"table\s+\d+.*|figure\s+\d+.*)$",
    re.I,
)
for i, text in enumerate(pages, 1):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates = [line for line in lines if heading.match(line) and len(line) < 150]
    print(f"PAGE {i}: {len(text.split())} words")
    for line in candidates:
        print("  ", line)
    if i in (1, len(pages)):
        print("  START:", " | ".join(lines[:8]))
        print("  END:", " | ".join(lines[-5:]))
print(f"EXTRACTED: {len(pages)} pages -> {output_path}")
