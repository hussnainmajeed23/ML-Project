"""Build the Step 17 presentation and live-demo guide from saved project outputs."""
from __future__ import annotations

import csv
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

import config

ROOT = config.ROOT
OUT = ROOT / "Presentation"
FIG = config.FIG
TABLES = config.TAB
DECK = OUT / "ML_Project_Presentation.pptx"
NAVY = RGBColor(18, 36, 64)
BLUE = RGBColor(33, 111, 183)
TEAL = RGBColor(32, 158, 150)
INK = RGBColor(35, 48, 65)
MUTED = RGBColor(93, 111, 131)
PALE = RGBColor(239, 245, 250)
WHITE = RGBColor(255, 255, 255)


def read_csv(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_row(rows: list[dict[str, str]], key: str) -> str:
    return next(row["Value"] for row in rows if row["Metric"] == key)


def make_notes(slide, points: list[str]) -> None:
    frame = slide.notes_slide.notes_text_frame
    frame.text = "\n".join(points)


def add_bullet(slide, x, y, w, text, size=21, color=INK):
    box = slide.shapes.add_textbox(x, y, w, Inches(0.53))
    p = box.text_frame.paragraphs[0]
    p.text = "•  " + text
    p.level = 0
    p.font.name = "Aptos"
    p.font.size = Pt(size)
    p.font.color.rgb = color
    return box


def add_base(prs: Presentation, title: str, section: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = WHITE
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.19))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    box = slide.shapes.add_textbox(Inches(0.65), Inches(0.42), Inches(11.9), Inches(0.65))
    tf = box.text_frame
    tf.text = title
    p = tf.paragraphs[0]
    p.font.name = "Aptos Display"
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = NAVY
    footer = slide.shapes.add_textbox(Inches(0.65), Inches(7.13), Inches(12), Inches(0.22))
    fp = footer.text_frame.paragraphs[0]
    fp.text = f"DIABETIC READMISSION MODELING   •   COURSE PROJECT                                      {section:02d} / 15"
    fp.font.name = "Aptos"
    fp.font.size = Pt(9)
    fp.font.color.rgb = MUTED
    return slide


def add_bullets(slide, items: list[str], x=Inches(0.85), y=Inches(1.55), w=Inches(11.5), gap=Inches(0.82), size=21):
    if len(items) > 5 or any(len(item) > 90 for item in items):
        raise ValueError(f"Slide bullets violate the brief: {items}")
    for i, item in enumerate(items):
        add_bullet(slide, x, y + gap * i, w, item, size)


def add_image(slide, filename: str, x=Inches(6.9), y=Inches(1.55), w=Inches(5.7), h=Inches(4.95)):
    path = FIG / filename
    if not path.exists():
        raise FileNotFoundError(path)
    slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def make_slide(prs, title, bullets, notes, image=None, section=None, **bullet_kwargs):
    number = section or len(prs.slides) + 1
    slide = add_base(prs, title, number)
    add_bullets(slide, bullets, **bullet_kwargs)
    if image:
        add_image(slide, image)
    make_notes(slide, notes)
    return slide


def build_deck() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "Comparative Analysis of Machine Learning Models for Diabetic Readmission Prediction"
    prs.core_properties.subject = "Course project presentation"

    overview = read_csv("dataset_overview.csv")
    split = read_csv("split_summary.csv")
    clean = read_csv("cleaning_log.csv")
    comparison = read_csv("test_results_table_a.csv")
    importance = read_csv("permutation_importance.csv")
    top_model = comparison[0]
    rf = next(row for row in comparison if row["model"] == "rf")
    xgb = next(row for row in comparison if row["model"] == "xgb")
    positive = metric_row(overview, "Target Positive Count (<30 days)")
    prevalence = metric_row(overview, "Target Positive Prevalence (%)")
    raw_n = metric_row(overview, "Total Encounters (Rows)")
    cleaned_n = next(row["Remaining_Rows"] for row in clean if row["Rule"].startswith("8."))
    train = next(row for row in split if row["Partition"].startswith("Train"))
    test = next(row for row in split if row["Partition"].startswith("Test"))

    slide = add_base(prs, "Predicting 30-Day Readmission in Diabetes", 1)
    title = slide.shapes.add_textbox(Inches(0.85), Inches(1.65), Inches(11.3), Inches(1.15))
    title.text_frame.text = "A patient-grouped comparison of machine learning models"
    p = title.text_frame.paragraphs[0]
    p.font.name = "Aptos Display"; p.font.size = Pt(31); p.font.bold = True; p.font.color.rgb = BLUE
    sub = slide.shapes.add_textbox(Inches(0.9), Inches(3.0), Inches(10.8), Inches(0.8))
    sub.text_frame.text = "Diabetes 130-US Hospitals | 1999–2008"
    sp = sub.text_frame.paragraphs[0]; sp.font.size = Pt(23); sp.font.color.rgb = MUTED
    author = slide.shapes.add_textbox(Inches(0.9), Inches(5.65), Inches(10.8), Inches(0.55))
    author.text_frame.text = "Hussnain Majeed (70146968) & Rimsha Mazhar (70147565)  •  Diabetic Readmission Prediction"
    author.text_frame.paragraphs[0].font.size = Pt(17)
    make_notes(slide, ["Introduce the prediction task and dataset.", "Explain that this is a comparative modeling project.", "Preview patient-grouped validation and held-out evaluation."])

    make_slide(prs, "The Problem", [
        "A 30-day return to hospital is a costly and clinically important outcome",
        f"The raw cohort contains {int(raw_n):,} encounters and {int(positive):,} positives",
        f"Positive prevalence is {prevalence}%: accuracy alone can mislead",
        "Goal: rank encounter risk to support review, not replace clinical judgment",
    ], ["Define the target as readmission within 30 days.", "The dataset is observational and administrative.", "Low prevalence motivates precision-recall evaluation.", "Clarify that predictions are not causal or autonomous decisions."])

    make_slide(prs, "Objectives and Questions", [
        "Compare seven candidate models with simple baselines",
        "Use patient-grouped validation to prevent patient overlap",
        "Q1: Which model ranks 30-day readmission risk best?",
        "Q2: What recall is achievable at a useful operating threshold?",
        "Q3: Which features and limitations matter for interpretation?",
    ], ["State the three project questions.", "Explain why patient grouping matches the intended generalization.", "Describe interpretation as predictive association, not causation."])

    make_slide(prs, "Dataset and Cohort", [
        f"{int(raw_n):,} encounters; {int(metric_row(overview, 'Unique Patients')):,} unique patients",
        f"{int(cleaned_n):,} encounters after documented exclusions",
        f"Train: {int(train['Encounters']):,} encounters; test: {int(test['Encounters']):,}",
        f"Target prevalence: {train['Readmission_Rate']} in both partitions",
    ], ["Describe the UCI Diabetes 130-US Hospitals cohort.", "Explain that the row counts are encounters, not people.", "Summarize exclusions in the cleaning log.", "Point out that patient groups are separated between partitions."], image="05_03_target_distribution.png")

    make_slide(prs, "Exploratory Data Analysis", [
        f"The positive class is {prevalence}% of raw encounters",
        "Explore missingness, encounter counts, numeric distributions and associations",
        "EDA supports data understanding; it does not establish causal effects",
    ], ["Use the target distribution plot to show class imbalance.", "Mention repeated encounters per patient.", "Describe EDA as descriptive and pre-modeling.", "Avoid treating correlations as causal explanations."], image="05_01_missing.png")

    make_slide(prs, "Preprocessing and Leakage Controls", [
        "Remove invalid gender and expired/hospice encounters; drop identifiers",
        "Drop weight (96.86% missing) and two zero-variance fields",
        "Impute, encode and scale inside the training pipeline",
        "Fit preprocessing within folds; keep patient ID only for grouping",
    ], ["Describe the logged cleaning operations.", "Emphasize that learned transformations are fitted on training data.", "Explain that patient_nbr is a grouping key, not a feature.", "Mention grouped train/test separation."])

    make_slide(prs, "Models Compared", [
        "Baselines: most frequent, stratified random and prior-inpatient logistic model",
        "Candidates: logistic regression, linear SVM, decision tree and random forest",
        "Also compare histogram gradient boosting, XGBoost and an MLP",
        "Tune with grouped five-fold CV using average precision",
    ], ["List the three baseline strategies.", "Describe the seven supervised candidate models.", "Tuning optimizes average precision on training folds.", "Do not imply that the held-out test set selected parameters."])

    make_slide(prs, "Evaluation Design", [
        "Primary metric: PR-AUC, interpreted against the positive prevalence",
        "Also report ROC-AUC and threshold metrics such as recall and F2",
        "Choose F2 thresholds on training-only out-of-fold predictions",
        "Use the grouped held-out test set once for confirmatory comparison",
    ], ["PR-AUC focuses on positive-class retrieval under imbalance.", "ROC-AUC is a complementary ranking metric.", "F2 weights recall more than precision; threshold choice is a trade-off.", "Test estimates are confirmatory, not a tuning signal."])

    slide = add_base(prs, "Held-Out Test Results", 9)
    rows = comparison
    x, y, widths = Inches(0.8), Inches(1.48), [Inches(5.7), Inches(2.5), Inches(2.5)]
    tbl = slide.shapes.add_table(len(rows) + 1, 3, x, y, sum(widths), Inches(4.9)).table
    for col, width in enumerate(widths): tbl.columns[col].width = width
    headers = ["Model", "PR-AUC", "ROC-AUC"]
    for c, value in enumerate(headers):
        cell = tbl.cell(0, c); cell.text = value; cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        for p in cell.text_frame.paragraphs:
            p.font.bold = True; p.font.color.rgb = WHITE; p.font.size = Pt(17)
    for i, row in enumerate(rows, 1):
        vals = [row["model_name"], f"{float(row['pr_auc']):.4f}", f"{float(row['roc_auc']):.4f}"]
        for c, value in enumerate(vals):
            cell = tbl.cell(i, c); cell.text = value; cell.fill.solid(); cell.fill.fore_color.rgb = PALE if i % 2 else WHITE
            for p in cell.text_frame.paragraphs: p.font.size = Pt(15); p.font.color.rgb = INK
    make_notes(slide, ["Compare all saved held-out test metrics.", "Random Forest has the highest PR-AUC among the listed candidates.", "The difference from XGBoost is small; avoid claiming a decisive win.", "Use the uncertainty intervals from the report fact sheet for context."])

    make_slide(prs, "Model Comparison", [
        f"Random Forest PR-AUC: {float(rf['pr_auc']):.4f}",
        f"XGBoost PR-AUC: {float(xgb['pr_auc']):.4f}",
        f"Best candidate: {top_model['model_name']} on test PR-AUC",
        "The absolute scores remain modest; ranking is not clinical utility",
    ], ["Read the comparison chart from PR-AUC.", "Random Forest and XGBoost are close.", "Compare the baselines to contextualize the scores.", "Clinical utility requires calibration and decision analysis."], image="11_model_comparison_bar.png")

    top_features = importance[:4]
    feats = ", ".join(row["feature"] for row in top_features[:3])
    make_slide(prs, "Which Features Matter?", [
        f"Top permutation signals include {feats}",
        "Permutation importance measures score change after feature shuffling",
        "Importance is model- and dataset-dependent, not a causal effect",
        "Use SHAP plots as complementary local and global explanations",
    ], ["Explain that permutation importance is computed on held-out data.", "Mention the leading feature names shown in the saved importance table.", "Warn that correlated features can share or mask importance.", "SHAP describes model behavior rather than causal mechanisms."], image="13_01_permutation_importance.png")

    make_slide(prs, "Key Findings", [
        f"Test PR-AUC: RF {float(rf['pr_auc']):.4f}; XGBoost {float(xgb['pr_auc']):.4f}",
        "Model ranking is similar across the strongest tree ensembles",
        "Recall-focused thresholds trade precision for more positive cases found",
        "Grouped splitting makes the evaluation more patient-independent",
    ], ["State the main comparison result with exact metrics.", "Summarize the threshold trade-off without equating recall with benefit.", "Tie patient grouping to a realistic split design.", "Mention the uncertainty intervals and subgroup checks in the report materials."])

    make_slide(prs, "Limitations", [
        "Single historical U.S. dataset; practice patterns may have changed",
        "Administrative variables and missing data limit clinical detail",
        "No external validation, prospective trial or causal analysis",
        "Small score differences and subgroup estimates carry uncertainty",
    ], ["Discuss temporal and geographic transportability.", "Describe limitations of administrative coding and missingness.", "Clarify that there is no external or prospective evaluation.", "Avoid claims that the model improves patient outcomes."])

    make_slide(prs, "Future Improvements", [
        "Validate on a newer, independent health system",
        "Assess calibration and decision-curve net benefit",
        "Review subgroup performance with clinical stakeholders",
        "Test workflow impact prospectively before deployment",
    ], ["Prioritize external validation.", "Explain the need for calibration and decision analysis.", "Describe stakeholder review and fairness assessment.", "Prospective evaluation is required before real-world use."])

    make_slide(prs, "Conclusion", [
        f"Random Forest leads test PR-AUC at {float(rf['pr_auc']):.4f}; XGBoost is close",
        "Patient-grouped evaluation and training-only preprocessing reduce leakage risk",
        "Results are a reproducible benchmark, not a deployment recommendation",
    ], ["Answer the model comparison question.", "Recap leakage-aware evaluation choices.", "State the need for validation beyond this dataset.", "Invite questions about metrics, design and limitations."])

    if len(prs.slides) != 15:
        raise AssertionError(f"Expected 15 slides, got {len(prs.slides)}")
    try:
        prs.save(DECK)
        print(f"Saved {DECK}")
    except PermissionError:
        alt_deck = OUT / "ML_Project_Presentation_updated.pptx"
        prs.save(alt_deck)
        print(f"Warning: {DECK} was locked; saved updated deck to {alt_deck}")


VIVA = [
    ("What is the target?", "Section 3: target definition and structural cleaning"),
    ("Why predict 30-day readmission?", "Section 1: problem and objectives"),
    ("What does patient leakage mean here?", "Section 4: grouped train/test split; Section 6: pipeline"),
    ("Why split by patient rather than encounter?", "Section 4: Train/Test Split"),
    ("How do you know patient IDs are not predictors?", "Section 6: preprocessing feature list and leakage checks"),
    ("How was class imbalance handled?", "Sections 7–9: baselines, models and tuning"),
    ("Why is PR-AUC the primary metric?", "Section 8: evaluation metrics and prevalence"),
    ("Why report ROC-AUC too?", "Section 8: evaluation metrics"),
    ("Why focus on recall and F2?", "Section 10: threshold selection"),
    ("How was the decision threshold selected?", "Section 10: training-only out-of-fold thresholding"),
    ("What is the precision-recall trade-off?", "Sections 10–11: threshold and test metrics"),
    ("Which models were compared?", "Sections 7–8: baselines and candidate models"),
    ("Why include a simple baseline?", "Section 7: Baseline Models"),
    ("How was hyperparameter tuning performed?", "Section 9: grouped five-fold search"),
    ("Did the test set influence tuning?", "Sections 9–11: tuning then confirmatory test"),
    ("What does grouped cross-validation do?", "Sections 8–9: group-aware folds"),
    ("How were missing values handled?", "Section 6: preprocessing pipeline"),
    ("Why drop weight?", "Section 6: missingness and feature filtering"),
    ("What is permutation importance?", "Section 13: interpretation"),
    ("What does SHAP explain?", "Section 13: interpretation"),
    ("Are important features causal?", "Section 13 and Section 15: interpretation limits"),
    ("What are the main limitations?", "Section 15: limitations"),
    ("Were sensitive attributes assessed?", "Section 12: subgroup analysis; Section 15: limitations"),
    ("Why is external validation needed?", "Section 15: limitations and future improvements"),
    ("What would be required before deployment?", "Section 15: future work and clinical validation"),
]


def build_demo_script() -> None:
    content = [
        "# Live Demo Script (7–10 minutes)", "",
        "## Demo order and timing", "",
        "| Time | Action | Notebook location |", "|---|---|---|",
        "| 0:00–0:45 | Open notebook and introduce the task | Section 1 |",
        "| 0:45–1:30 | Load data and show cohort shape | Section 2 |",
        "| 1:30–2:15 | Show target and cleaning decisions | Section 3 |",
        "| 2:15–3:00 | Explain patient-grouped split | Section 4 |",
        "| 3:00–4:00 | Show preprocessing pipeline | Section 6 |",
        "| 4:00–5:15 | Run a quick prediction on a few test rows | Sections 11 and 16; load saved model/cache |",
        "| 5:15–6:15 | Show PR-AUC and threshold metrics | Sections 10–11 |",
        "| 6:15–7:00 | Show one comparison or interpretation plot | Section 11 or 13 |",
        "| 7:00–8:00 | Summarize limitations and answer questions | Section 15 |", "",
        "For the quick prediction, use the saved fitted pipeline and a few held-out feature rows; do not refit or tune during the demo.",
        "", "## Likely viva questions", "",
    ]
    for index, (question, where) in enumerate(VIVA, 1):
        content.append(f"{index}. **{question}** — {where}")
    (OUT / "demo_script.md").write_text("\n".join(content) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_deck()
    build_demo_script()
    print(f"Created {DECK} with 15 slides and {len(VIVA)} viva questions.")
