"""Reproduce the two sets of archived results and all six manuscript figures."""
from pathlib import Path
import subprocess,sys
from data import ROOT

def run(name,*args):
    subprocess.run([sys.executable,str(ROOT/'scripturi'/name),*map(str,args)],check=True,cwd=ROOT)
def main():
    run('reproduce_article.py')
    run('reproduce_refit.py')
    out=ROOT/'figuri_manuscris_reproduse'
    out.mkdir(exist_ok=True)
    from shutil import copyfile
    for i in (3,4):
        copyfile(ROOT/'rezultate_reproduse'/'figuri_articol'/f'figura_{i}.png',out/f'figura_{i}.png')
    run('generate_business_figures.py','--output',out)
    run('generate_refit_figures.py','--run-dir',ROOT/'rezultate_refit_referinta/all_stride1_latency0/seed_13','--output',out)
    assert all((out/f'figura_{i}.png').is_file() for i in range(1,7))
    print('PASS: six figures generated; fonts may differ by environment.')
if __name__=='__main__':main()
