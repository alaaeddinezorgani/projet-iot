"""Exécute Scenario_C_Distillation_synthetic.ipynb pour toutes les paires (KIND, SCENARIO) et range les sorties à côté de ce script.

Usage :  python run_all.py --repo /chemin/vers/projet-iot [--kinds gain offset] [--scenarios b1to9] [--quick] [--summary-only]
Quand les 12 paires sont présentes, regénère aussi summary/ (make_summary.py : tableaux, Holm global, macro-F1, figures).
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
ap.add_argument("--summary-only", action="store_true", help="ne relance rien : regénère seulement summary/ à partir des results_* existants")
args = ap.parse_args()

def make_summary():
    import subprocess
    missing = [f"results_{k}_{s}" for k in KINDS for s in SCENARIOS if not os.path.isfile(os.path.join(HERE, f"results_{k}_{s}", "kd_paired_stats.csv"))]
    if missing:
        print(f"summary/ non regénéré : il manque {len(missing)} dossier(s) de résultats ({', '.join(missing[:3])}...)")
        return
    subprocess.run([sys.executable, os.path.join(HERE, "make_summary.py")], check=True)

if args.summary_only:
    make_summary()
    sys.exit(0)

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
        runs_name = "runs_quicktest" if args.quick else "runs"
        runs_src = os.path.join(work, runs_name)
        res_name = f"results_{kind}_{scen}" + ("_quicktest" if args.quick else "")
        runs_dst = os.path.join(HERE, runs_name)
        os.makedirs(runs_dst, exist_ok=True)
        # runs obsolètes : on supprime d'abord TOUS les runs de cette paire (un ancien run d'une autre configuration ne doit pas survivre)
        mine = re.compile(rf"^gas_mlp_(kd|nokd)_{kind}_{scen}_h\d+_s\d+_v1$")
        for d in os.listdir(runs_dst):
            if mine.match(d):
                shutil.rmtree(os.path.join(runs_dst, d))
        for d in os.listdir(runs_src):
            shutil.copytree(os.path.join(runs_src, d), os.path.join(runs_dst, d))
        n_mine = sum(1 for d in os.listdir(runs_dst) if mine.match(d))
        assert n_mine == 8, f"{kind}/{scen} : {n_mine} runs sauvegardés au lieu de 8 (4 tailles × KD/sans KD)"
        shutil.rmtree(os.path.join(HERE, res_name), ignore_errors=True)
        shutil.copytree(os.path.join(work, res_name), os.path.join(HERE, res_name))
        shutil.rmtree(work, ignore_errors=True)
        print(f"{kind} / {scen} : OK en {time.time() - t0:.0f} s", flush=True)

# runs inconnus (obsolètes) : on les signale, on ne supprime jamais ce qu'on ne reconnaît pas
known = re.compile(r"^gas_mlp_(kd|nokd)_(%s)_(%s)_h\d+_s\d+_v1$" % ("|".join(KINDS), "|".join(SCENARIOS)))
runs_dir = os.path.join(HERE, "runs_quicktest" if args.quick else "runs")
stale = [d for d in sorted(os.listdir(runs_dir)) if not known.match(d)] if os.path.isdir(runs_dir) else []
if stale:
    print(f"⚠️ {len(stale)} dossier(s) de {os.path.basename(runs_dir)}/ ne correspondent à aucune des 12 paires (obsolètes ?) : {stale[:3]}...")
if not args.quick:
    make_summary()
