import json, datetime as dt
import matplotlib.pyplot as plt
from config import FIG, VER

_RESULTS = []

def check(name: str, condition: bool, detail: str = "") -> bool:
    """Record and print one verification check. Never raises, so all checks run."""
    status = "PASS" if condition else "FAIL"
    _RESULTS.append({"check": name, "status": status, "detail": str(detail)})
    print(f"[{status}] {name} {('- ' + str(detail)) if detail else ''}")
    return bool(condition)

def save_verification(step: int, note: str = "") -> bool:
    """Write step_XX.json, append to progress.md, return True only if every check passed."""
    ok = all(r["status"] == "PASS" for r in _RESULTS)
    (VER / f"step_{step:02d}.json").write_text(json.dumps(_RESULTS, indent=2))
    with open(VER / "progress.md", "a") as f:
        f.write(f"- {dt.datetime.now():%Y-%m-%d %H:%M} | STEP {step:02d} | "
                f"{'PASS' if ok else 'FAIL'} | {note}\n")
    _RESULTS.clear()
    return ok

def savefig(name: str):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
