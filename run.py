"""Cross-platform equivalent of run.sh."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def run(*a):subprocess.run([sys.executable,*a],cwd=ROOT,check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--demo",action="store_true")
    p.add_argument("--baseline",action="store_true")
    a=p.parse_args()
    if a.baseline:run("-m","src.evaluate","--config","configs/demo.yaml" if a.demo else "configs/default.yaml","--split","validation","--baseline-only","--out","results/demo/baseline_validation" if a.demo else "results/baseline_validation")
    else:
        cfg="configs/demo.yaml" if a.demo else "configs/default.yaml"
        out="results/demo" if a.demo else "results"
        fig="figures/demo" if a.demo else "figures"
        run("-m","src.evaluate","--config",cfg,"--split","validation","--out",out+"/validation")
        run("-m","src.evaluate","--config",cfg,"--split","test","--out",out+"/main")
        run("-m","src.ablation","--config",cfg,"--split","test","--out",out+"/ablations")
        run("-m","src.failure_analysis","--config",cfg,"--input",out+"/main","--out",fig+"/failures")

        if not a.demo:
            run("-m","scripts.statistical_analysis")
            run("-m","scripts.plot_final_results")
