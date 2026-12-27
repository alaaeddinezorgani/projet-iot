"""Exécute Scenario_C_Distillation_synthetic.ipynb pour toutes les paires (KIND, SCENARIO) et range les sorties à côté de ce script.

Usage :  python run_all.py --repo /chemin/vers/projet-iot [--kinds gain offset] [--scenarios b1to9] [--quick]
Prérequis : pip install nbformat nbconvert ipykernel torch onnx onnxruntime onnxscript pyyaml scikit-learn scipy pandas matplotlib
"""
import argparse, os, re, shutil, sys, tempfile, time
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

KINDS = ["noise", "offset", "gain", "sensor_failure"]
SCENARIOS = ["b1to9", "b1", "b1_depuis_b1to9"]
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="dossier du dépôt projet-iot (CSV et model.pt des teachers)")
ap.add_argument("--kinds", nargs="*", default=KINDS)
ap.add_argument("--scenarios", nargs="*", default=SCENARIOS)
ap.add_argument("--quick", action="store_true", help="mini-run (QUICK_TEST = True) pour vérifier que tout marche")
args = ap.parse_args()

template = nbformat.read(os.path.join(HERE, "Scenario_C_Distillation_synthetic.ipynb"), as_version=4)
for kind in args.kinds:
    for scen in args.scenarios:
        work = tempfile.mkdtemp(prefix=f"kd_{kind}_{scen}_")
        shutil.copy(os.path.join(args.repo, f"04-data/synthetic_easier/Datasets_Split/synthetic_{kind}.csv"), work)
        for t in ("b1", "b1to9"):
            run = f"gas_mlp_fp32_{t}_v1_{kind}"
            os.makedirs(os.path.join(work, "baseline_models", run))
            shutil.copy(os.path.join(args.repo, f"08-misc/models/synthetic_models/baseline/{kind}/base_{kind}/runs/{run}/model.pt"),
                        os.path.join(work, "baseline_models", run))
        nb = nbformat.from_dict(template)
        for c in nb.cells:
            if c.cell_type == "code":
                c.source = re.sub(r'^KIND = "\w+"', f'KIND = "{kind}"', c.source, flags=re.M)
                c.source = re.sub(r'^SCENARIO = "\w+"', f'SCENARIO = "{scen}"', c.source, flags=re.M)
                if args.quick:
                    c.source = c.source.replace("QUICK_TEST = False", "QUICK_TEST = True")
        t0 = time.time()
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": work}})
        runs_src = os.path.join(work, "runs_quicktest" if args.quick else "runs")
        res_name = f"results_{kind}_{scen}" + ("_quicktest" if args.quick else "")
        os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
        for d in os.listdir(runs_src):
            shutil.rmtree(os.path.join(HERE, "runs", d), ignore_errors=True)
            shutil.copytree(os.path.join(runs_src, d), os.path.join(HERE, "runs", d))
        shutil.rmtree(os.path.join(HERE, res_name), ignore_errors=True)
        shutil.copytree(os.path.join(work, res_name), os.path.join(HERE, res_name))
        shutil.rmtree(work, ignore_errors=True)
        print(f"{kind} / {scen} : OK en {time.time() - t0:.0f} s", flush=True)
