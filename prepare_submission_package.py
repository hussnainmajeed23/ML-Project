"""
Assemble the finalized, ready-to-submit folder and zip archive:
- Named according to the project idea: Diabetic_Readmission_ML_Project
- Also maintains GroupXX_ML_Project for backward compatibility
- Keeps all main submission deliverables (PDF Report, PPTX Presentation, Jupyter Notebook, Links, README)
  directly at the root of the submission folder for immediate access, while keeping the full Code,
  Dataset, Report, and Presentation trees organized underneath.
- Excludes demo_script.md, internal build guides, and temporary caches.
"""

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def copy_tree_filtered(src_dir: Path, dst_dir: Path, exclude_names=None, exclude_suffixes=None):
    if exclude_names is None:
        exclude_names = set()
    if exclude_suffixes is None:
        exclude_suffixes = set()
        
    for p in src_dir.rglob("*"):
        if any(part in {"__pycache__", ".ipynb_checkpoints", ".git", ".mplconfig", ".vscode"} for part in p.parts):
            continue
        if p.name in exclude_names or p.suffix in exclude_suffixes or p.name.startswith(("~$", ".")):
            continue
            
        rel = p.relative_to(src_dir)
        target = dst_dir / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif p.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)


def build_package(folder_name: str):
    submit_dir = ROOT / folder_name
    zip_path = ROOT / f"{folder_name}.zip"
    
    print(f"\n==========================================")
    print(f"Assembling package: {folder_name}")
    print(f"==========================================")
    
    # 1. Clean previous build if exists
    if submit_dir.exists():
        shutil.rmtree(submit_dir)
    submit_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Copy Code/
    print("Copying Code/...")
    copy_tree_filtered(
        ROOT / "Code",
        submit_dir / "Code",
        exclude_names={"ML_Project_Presentation_new.pptx"},
        exclude_suffixes={".pyc"}
    )
    
    # 3. Copy Dataset/
    print("Copying Dataset/...")
    copy_tree_filtered(ROOT / "Dataset", submit_dir / "Dataset")
    
    # 4. Copy Report/
    print("Copying Report/...")
    copy_tree_filtered(
        ROOT / "Report",
        submit_dir / "Report",
        exclude_names={"REPORT_STATUS.md", "search_log.md", "generate_pdf.py", "generate_report.py"}
    )
    
    # Verify PDF is in submission Report
    if (ROOT / "Report" / "ML_Project_Report.pdf").exists():
        shutil.copy2(ROOT / "Report" / "ML_Project_Report.pdf", submit_dir / "Report" / "ML_Project_Report.pdf")
        
    # 5. Copy Presentation/
    print("Copying Presentation/...")
    pres_dst = submit_dir / "Presentation"
    pres_dst.mkdir(parents=True, exist_ok=True)
    
    updated_deck = ROOT / "Presentation" / "ML_Project_Presentation_updated.pptx"
    orig_deck = ROOT / "Presentation" / "ML_Project_Presentation.pptx"
    
    if updated_deck.exists():
        shutil.copy2(updated_deck, pres_dst / "ML_Project_Presentation.pptx")
    elif orig_deck.exists():
        shutil.copy2(orig_deck, pres_dst / "ML_Project_Presentation.pptx")
        
    # 6. Copy root metadata files
    print("Copying root metadata files (README.md, Links.txt, requirements.txt)...")
    shutil.copy2(ROOT / "README.md", submit_dir / "README.md")
    shutil.copy2(ROOT / "Links.txt", submit_dir / "Links.txt")
    if (ROOT / "requirements.txt").exists():
        shutil.copy2(ROOT / "requirements.txt", submit_dir / "requirements.txt")
        
    # 7. ALSO copy primary deliverables directly to root of the submission folder
    # This satisfies "keep all the submission things in one folder" so anyone opening the folder
    # sees the Report PDF, Presentation Deck, and Master Notebook immediately!
    print("Placing direct copies of primary deliverables at submission folder root...")
    if (submit_dir / "Report" / "ML_Project_Report.pdf").exists():
        shutil.copy2(submit_dir / "Report" / "ML_Project_Report.pdf", submit_dir / "ML_Project_Report.pdf")
    if (pres_dst / "ML_Project_Presentation.pptx").exists():
        shutil.copy2(pres_dst / "ML_Project_Presentation.pptx", submit_dir / "ML_Project_Presentation.pptx")
    if (submit_dir / "Code" / "ML_Project.ipynb").exists():
        shutil.copy2(submit_dir / "Code" / "ML_Project.ipynb", submit_dir / "ML_Project.ipynb")
        
    # 8. Package ZIP archive
    print(f"Creating submission archive {zip_path.name}...")
    if zip_path.exists():
        zip_path.unlink()
        
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for p in sorted(submit_dir.rglob("*")):
            if p.is_file():
                arcname = p.relative_to(ROOT).as_posix()
                archive.write(p, arcname)
                
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Submission ZIP created successfully: {zip_path.name} ({zip_size_mb:.2f} MB)")
    
    # Integrity check
    with zipfile.ZipFile(zip_path, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Corrupt file in ZIP: {bad}")
            
    print(f"Folder: {submit_dir.name} (Total items: {len(list(submit_dir.rglob('*')))})")
    print(f"Zip:    {zip_path.name} ({zip_size_mb:.2f} MB)")


def main():
    # Build package with Project Idea Name
    build_package("Diabetic_Readmission_ML_Project")
    
    # Also maintain GroupXX_ML_Project for backward compatibility
    build_package("GroupXX_ML_Project")
    
    print("\nAll submission packages assembled and verified successfully!")

if __name__ == "__main__":
    main()
