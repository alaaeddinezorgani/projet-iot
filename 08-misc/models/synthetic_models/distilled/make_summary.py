"""Regénère summary/ à partir des 12 dossiers results_<variante>_<scénario>/ (appelé par run_all.py, ou à la main : python make_summary.py).

Sorties (dossier summary/) :
  all_paired.csv        80 tests d'accuracy (48 sur le batch 10 + 32 sur les batches 4-10 de b1 et b1_depuis_b1to9),
                        avec p_holm (famille de 4 tailles) ET p_holm_global80 (Holm sur les 80 tests)
  macro_f1_paired.csv   48 tests de macro-F1 (périmètre de test de chaque scénario), p_holm et p_holm_global48
  teachers.csv          accuracy des teachers (mesurée / annoncée) ; teacher_check.csv : batch par batch
  selected.csv          (T, α) retenus ; global_holm_80.csv : les résultats significatifs après Holm global
  fig_baseline_vs_teacher_b10.png, fig_gain_b10.png, fig_gain_b4_10.png
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "summary")
KINDS = ["noise", "offset", "gain", "sensor_failure"]
SCENS = ["b1to9", "b1", "b1_depuis_b1to9"]
TIERS = ["S32", "S16", "S8", "S4"]
os.makedirs(OUT, exist_ok=True)


def holm(p):
    """Correction de Holm-Bonferroni (valeurs p ajustées, dans l'ordre d'entrée)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


rows, macro, teach, check, sel = [], [], [], [], []
for k in KINDS:
    for s in SCENS:
        d = os.path.join(HERE, f"results_{k}_{s}")
        cfg = json.load(open(os.path.join(d, "kd_config.json")))
        stats = pd.read_csv(os.path.join(d, "kd_paired_stats.csv"))
        acc = stats[stats.metric == "acc_mean"].set_index("tier")
        fid = stats[stats.metric == "fidelity_mean"].set_index("tier")
        f1 = stats[stats.metric == "macro_f1"].set_index("tier")
        scope_test = "b10" if s == "b1to9" else "b4_10"   # périmètre de test du scénario (aussi celui de la macro-F1 et de la fidélité)
        for t in TIERS:
            r = acc.loc[t]
            rows.append(dict(kind=k, scenario=s, tier=t, params=r.params, base=r.baseline, kd=r.kd, gain=r.gain, lo=r.ci95_low, hi=r.ci95_high,
                             p=r.p_value, p_holm=r.p_holm, win=r.win_rate, scope=scope_test,
                             fid_base=fid.loc[t, "baseline"], fid_kd=fid.loc[t, "kd"], fid_gain=fid.loc[t, "gain"], fid_pholm=fid.loc[t, "p_holm"]))
            r = f1.loc[t]
            macro.append(dict(kind=k, scenario=s, tier=t, scope=scope_test, base=r.baseline, kd=r.kd, gain=r.gain, lo=r.ci95_low, hi=r.ci95_high, p=r.p_value, p_holm=r.p_holm))
        if s != "b1to9":   # batch 10 seul, pour les scénarios dont le test couvre les batches 4-10
            b10 = pd.read_csv(os.path.join(d, "kd_paired_batch10.csv")).set_index("tier")
            for t in TIERS:
                r = b10.loc[t]
                rows.append(dict(kind=k, scenario=s, tier=t, params=r.params, base=r.baseline, kd=r.kd, gain=r.gain, lo=r.ci95_low, hi=r.ci95_high,
                                 p=r.p_value, p_holm=r.p_holm, win=r.win_rate, scope="b10"))
        tc = cfg["teacher"]
        rep = tc["acc_per_batch_reported_by_author"]
        meas = tc["acc_per_batch_measured_here"]
        seen = [int(b) for b in tc["trained_on_batches"]]
        teach.append(dict(kind=k, scenario=s, teacher=tc["key"], epochs=tc["epochs_in_meta"], acc_seen=np.mean([meas[str(b)] for b in seen]),
                          acc10_meas=meas["10"], acc10_rep=rep.get("10"), maxgap_pt=tc["max_gap_pt_on_unseen_batches"], acc_4_9=np.mean([meas[str(b)] for b in range(4, 10)]),
                          model_pt_sha256_16=tc["model_pt_sha256_16"]))
        for b, a in rep.items():
            check.append(dict(kind=k, teacher=tc["key"], batch=int(b), acc_reported=a, acc_measured=meas[b], gap_pt=round(100 * (meas[b] - a), 2)))
        for tier, v in cfg["distillation"]["selected"].items():
            sel.append(dict(kind=k, scenario=s, tier=tier, T=v["T"], alpha=v["alpha"]))

A = pd.DataFrame(rows)
M = pd.DataFrame(macro)
Tt = pd.DataFrame(teach).drop_duplicates(["kind", "teacher"])
C = pd.DataFrame(check).drop_duplicates(["kind", "teacher", "batch"])
S = pd.DataFrame(sel)

assert len(A) == 80, f"attendu 80 tests d'accuracy, trouvé {len(A)}"
A["p_holm_global80"] = holm(A.p.values)
M["p_holm_global48"] = holm(M.p.values)
A.to_csv(os.path.join(OUT, "all_paired.csv"), index=False)
M.to_csv(os.path.join(OUT, "macro_f1_paired.csv"), index=False)
Tt.to_csv(os.path.join(OUT, "teachers.csv"), index=False)
C.to_csv(os.path.join(OUT, "teacher_check.csv"), index=False)
S.to_csv(os.path.join(OUT, "selected.csv"), index=False)

# ── résultats significatifs après Holm global ──
G = pd.concat([A.assign(metric="accuracy", p_global=A.p_holm_global80)[["metric", "kind", "scenario", "tier", "scope", "gain", "lo", "hi", "p", "p_holm", "p_global"]],
               M.assign(metric="macro_f1", p_global=M.p_holm_global48)[["metric", "kind", "scenario", "tier", "scope", "gain", "lo", "hi", "p", "p_holm", "p_global"]]])
G = G[G.p_global < 0.05].sort_values(["metric", "p_global"])
G["effet"] = np.where(G.gain > 0, "gain", "perte")
G.to_csv(os.path.join(OUT, "global_holm_80.csv"), index=False)
print(f"Holm global : {int((A.p_holm_global80 < 0.05).sum())} / 80 tests d'accuracy significatifs ; {int((M.p_holm_global48 < 0.05).sum())} / 48 tests de macro-F1")
print(G.round(4).to_string(index=False))

# ── figures ──
ACC, GREY, REF = "#1f6fd6", "#b8b8ae", "#777777"
fmt = lambda v: f"{v:.3f}".replace(".", ",")

# 1) baseline → KD et teacher, batch 10, b1to9
b = A[(A.scenario == "b1to9") & (A.scope == "b10")]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True)
for ax, k in zip(axs, KINDS):
    d = b[b.kind == k].set_index("tier").loc[TIERS]
    tacc = Tt[(Tt.kind == k) & (Tt.teacher == "b1to9")].acc10_meas.iloc[0]
    x = np.arange(4)
    ax.vlines(x, d.base, d.kd, color=GREY, lw=2)
    ax.scatter(x, d.base, color=GREY, s=45, zorder=3, label="sans KD")
    ax.scatter(x, d.kd, color=ACC, s=45, zorder=4, label="avec KD")
    ax.axhline(tacc, color=REF, ls="--", lw=1.2)
    left = (k == "noise")   # évite le marqueur S4 (proche de la ligne du teacher)
    ax.text(-0.45 if left else 3.45, tacc - 0.006, f"teacher {fmt(tacc)}", ha="left" if left else "right", va="top", fontsize=8, color=REF)
    ax.set_xticks(x, TIERS); ax.set_title(k, fontsize=10, fontweight="bold"); ax.set_xlim(-0.5, 3.5)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axs[0].set_ylabel("accuracy, batch 10"); axs[0].set_ylim(0.52, 1.0)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.suptitle("b1to9 : accuracy des students sans/avec KD et du teacher (batch 10)", fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, "fig_baseline_vs_teacher_b10.png"), dpi=150); plt.close(fig)

# 2) gains avec IC95 (forest) : un panneau par variante
def forest(scope, scens, fname, title):
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), sharey=True)
    sub = A[(A.scope == scope) & (A.scenario.isin(scens))]
    ylo, yhi = 100 * sub.lo.min() - 2, 100 * sub.hi.max() + 4
    for ax, k in zip(axs.ravel(), KINDS):
        d = A[(A.kind == k) & (A.scope == scope) & (A.scenario.isin(scens))]
        pos, labs = [], []
        for si, s in enumerate(scens):
            for ti, t in enumerate(TIERS):
                r = d[(d.scenario == s) & (d.tier == t)].iloc[0]
                x = si * 5 + ti
                sig = r.p_holm < 0.05
                ax.vlines(x, 100 * r.lo, 100 * r.hi, color=(ACC if sig else GREY), lw=2.2 if sig else 1.5)
                ax.scatter([x], [100 * r.gain], color=(ACC if sig else GREY), s=40 if sig else 26, zorder=3)
                if sig:
                    ax.annotate(f"{100 * r.gain:+.1f}".replace("-", "−").replace(".", ","), (x, 100 * r.hi), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, fontweight="bold")
                pos.append(x); labs.append(t)
            ax.text(si * 5 + 1.5, -0.2, scens[si], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#555")
        ax.axhline(0, color="#888", lw=1); ax.set_ylim(ylo, yhi)
        ax.set_xticks(pos, labs, fontsize=7); ax.set_title(k, fontsize=10, fontweight="bold", loc="left")
        ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    for ax in axs[:, 0]: ax.set_ylabel("gain de la KD (points d'accuracy)")
    fig.suptitle(title + "  (bleu : p_Holm < 0,05 dans la famille de 4 tailles)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)

forest("b10", SCENS, "fig_gain_b10.png", "Gain de la KD sur le batch 10 (IC 95 %)")
forest("b4_10", ["b1", "b1_depuis_b1to9"], "fig_gain_b4_10.png", "Gain de la KD sur les batches 4 à 10 (IC 95 %)")
print("summary/ regénéré :", ", ".join(sorted(os.listdir(OUT))))
