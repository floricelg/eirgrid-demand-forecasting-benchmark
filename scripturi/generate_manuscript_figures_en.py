"""Generate all six English manuscript figures from archived results and source data."""
from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import shutil
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--output",type=Path,default=ROOT/"figuri_manuscris_EN")
a=p.parse_args()
out=a.output.resolve()
out.mkdir(parents=True,exist_ok=True)
def run(name,*args):
    subprocess.run([sys.executable,str(ROOT/"scripturi"/name),*map(str,args)],check=True)
run("generate_business_figures_en.py","--output",out)
run("generate_refit_figures_en.py","--run-dir",ROOT/"rezultate_refit_referinta/all_stride1_latency0/seed_13","--output",out)
with tempfile.TemporaryDirectory() as t:
    run("generate_article_figures_en.py","--output",t)
    for n in (3,4):
        shutil.copy2(Path(t)/f"figura_{n}.png",out)
