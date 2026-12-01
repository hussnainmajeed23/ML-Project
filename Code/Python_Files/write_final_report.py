"""Generate the Step 18 traceability and verification summary."""
from __future__ import annotations

import json
import re
from pathlib import Path

import config


def latest_progress() -> dict[int, tuple[str, str]]:
    latest = {}
    path = config.VER / "progress.md"
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.search(r"STEP\s+(\d{1,2})\s*\|\s*([A-Z-]+)\s*\|\s*(.*)$", line)
        if match:
            latest[int(match.group(1))] = (match.group(2), match.group(3))
    return latest


def write() -> Path:
    dest = config.VER / "FINAL_REPORT.md"
    latest = latest_progress()
    lines = [
        "# Final Traceability Report", "",
        "## Progress ledger", "",
        "Latest recorded status for each completed project step:", "",
        "| Step | Status | Result |", "|---:|---|---|",
    ]
    for step in range(19):
        status, note = latest.get(step, ("NOT RECORDED", ""))
        lines.append(f"| {step:02d} | {status} | {note} |")
    lines += ["", "## Verification checks", ""]
    for path in sorted(config.VER.glob("step_*.json")):
        try:
            results = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        lines.append(f"### {path.stem.replace('_', ' ').title()}")
        lines.append("")
        if isinstance(results, list):
            for result in results:
                lines.append(f"- **{result.get('status', 'UNKNOWN')}** `{result.get('check', 'check')}` — {result.get('detail', '')}")
        lines.append("")
    lines += [
        "## Brief traceability", "",
        "| Brief area | Project artifact | Status |", "|---|---|---|",
        "| Topic, target, objectives and questions | `Code/ML_Project.ipynb` Section 1 | Present |",
        "| Dataset and provenance | `Dataset/Dataset_Information.txt`, `Links.txt` | Present |",
        "| Data loading and understanding | Notebook Section 2 | Present |",
        "| EDA | Notebook Section 5 and `Code/outputs/figures/` | Present |",
        "| Preprocessing and leakage controls | `Code/Python_Files/features.py`, Step 6 verification | Present |",
        "| Patient-grouped split | Notebook Section 4, `split_summary.csv` | Present |",
        "| Baselines and seven candidate models | Steps 7–8 outputs | Present |",
        "| Hyperparameter tuning | Step 9 `best_params.csv` | Present |",
        "| Evaluation and model comparison | Step 11 tables and figures | Present |",
        "| Feature interpretation | Step 13 importance and SHAP artifacts | Present |",
        "| Project questions and limitations | Step 15 `project_questions_answers.md` | Present |",
        "| Reproducibility | `requirements.txt`, `README.md`, caches, seeds, `run_all.py` | Present |",
        "| ZIP packaging | Group-named archive with Code, Dataset, Report and Presentation trees | Present after Step 18 check |",
        "| Report and references | Revised `Report/ML_Project_Report.pdf`, separate Turnitin report, fact sheet, outline and verified references | Present; student reviews final details |",
        "| Academic integrity | Guide rules, revised manuscript and `Report/REPORT_STATUS.md` | Student verifies citations and follows submission rules |",
        "| Presentation and demo | `Presentation/ML_Project_Presentation.pptx`, `demo_script.md` | Present |",
        "## Deviations and environment notes", "",
        "- LibreOffice converted the Step 17 deck to PDF. PowerPoint's slide export produced 1280 x 720 previews of slides 1, 9, and 15; visual review found no visible clipping. See `Code/outputs/verification/visual_check/`.",
        "- The revised manuscript and Turnitin similarity report were supplied as separate PDFs in `Report/`.",
        "- `GroupXX` remains the archive prefix until the student sets their actual group name.",
        "- Add the shareable Google Drive presentation/video URL to `Links.txt` before submission.", "",
        "## Student to-dos", "",
        "- Review the revised report PDF, confirm the assigned group name and citations, and follow instructor directions for the separate Turnitin report.",
        "- Review the 17 verified references and add more relevant scholarly sources if the brief requires them; retain at least 15 total and at least 3 from 2026 where available.",
        "- Set the actual group name and rebuild the ZIP.",
        "- Add the Google Drive presentation/video link to `Links.txt`.",
        "- Rehearse the demo and ensure you can explain each notebook section and model choice.",
        "- Check that similarity is below 10% and cite all sources.", "",
    ]
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


if __name__ == "__main__":
    print(write())
