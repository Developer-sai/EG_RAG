"""Run the 15 induction questions on the Civil Service manual in the app's setting and save a readable report.
    python eval/run_induction15.py            (needs the OpenRouter key in .env and internet)
Writes results/induction15.txt. Nothing is scored automatically: read the evidence and judge each answer yourself."""
import subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
qs = [q.strip() for q in (root / "eval" / "questions_induction15.txt").read_text(encoding="utf-8").splitlines() if q.strip()]
pdf = root / "data" / "extra" / "14_Civil_Service_Induction_Manual_2008_En.pdf"
res = subprocess.run([sys.executable, "-X", "utf8", str(root / "ask.py"), str(pdf), *qs, "--save-images", str(root / "results" / "induction15_pages")],
                     capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=root)
(root / "results" / "induction15.txt").write_text((res.stdout or "") + (res.stderr or ""), encoding="utf-8")
print("saved results/induction15.txt")
