"""Publication figures for the frozen Manhattan evidence."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ARMS=("gpt","nextlat")
SEEDS=(1234,1235,1236)
COLORS=("#23647e","#b45931")
LABELS=("NTP","Full NextLat")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def finalize(fig, out, stem):
    for suffix in ("pdf","svg","png"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rank(raw, tables, out, ranks):
    expected = {(s,a) for s in SEEDS for a in ARMS}
    assert set(ranks)==expected and len({r["rank_input_sha256"] for r in ranks.values()})==1
    assert {tuple(r["rank_input_shape"]) for r in ranks.values()}=={(256,256)}
    names = list(ranks[SEEDS[0],ARMS[0]]["layers"])
    row=[]
    fig, (ax, bx) = plt.subplots(1,2,figsize=(7.4,2.8),width_ratios=[2.2,1.25],layout="constrained")
    for arm,label,color in zip(ARMS,LABELS,COLORS):
        matrix=[]
        extraction=[]
        for s in SEEDS:
            x=ranks[s,arm]
            stages=x["layers"]
            matrix.append([stages[n]["effective_rank"] for n in names])
            extraction.append([stages[x["controlled_release_extraction"]]["effective_rank"],
                               stages[x["correct_extraction"]]["effective_rank"]])
            ax.plot(names,matrix[-1],c=color,alpha=.35,lw=.8)
            bx.plot([0,1],extraction[-1],color=color,alpha=.35,lw=.8,marker="o",ms=3)
            row.extend({"seed":s,"arm":arm,"stage":n,"rank":stages[n]["effective_rank"],
                        "clamp_after_normalizing_rank":stages[n]["clamp_after_normalizing_rank"],
                        "used_by_released_extraction":n==x["controlled_release_extraction"],
                        "used_by_final_extraction":n==x["correct_extraction"],
                        "rank_input_sha256":x["rank_input_sha256"]} for n in names)
        ax.plot(names,np.mean(matrix,axis=0),c=color,label=label,marker="o",ms=3,lw=1.5)
        bx.plot([0,1],np.mean(extraction,axis=0),color=color,marker="o",ms=4,lw=1.5)
    with (tables/"rank_by_layer.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=row[0])
        writer.writeheader()
        writer.writerows(row)
    ax.set_xticks(range(len(names)),["Emb."]+[str(i) for i in range(1,len(names)-1)]+["Norm"])
    ax.set_ylabel("Effective rank")
    ax.set_xlabel("Transformer block or activation")
    ax.set_title("A   Layerwise rank",loc="left")
    bx.set_title("B   Extraction audit",loc="left")
    bx.set_xticks([0,1],["Released\nselection","Final\nlayer"])
    bx.set_xlim(-.25,1.25)
    for p in (ax,bx): p.grid(axis="y")
    ax.legend(loc="center right",frameon=False)
    finalize(fig,out,"rank-audit")


def suffix(tables,out):
    rows = read(tables/"suffix_acceptance.csv")
    r = {(x["protocol"],float(x["min_probability_strict_gt"]),int(x["k"])): x
         for x in rows if x["seed"]=="mean"}
    ks=[1,5,10,20,30]
    eps=[.001,.003,.01,.03,.1]
    full="archived_full_suffix"
    balanced="length_bin_and_eos_matched"
    fig, (a,b,c) = plt.subplots(1,3,figsize=(9.2,2.75),layout="constrained")
    for metric,label,color in zip(("ntp","nextlat"),LABELS,COLORS):
        a.plot(ks,[100*float(r[full,.01,k][metric]) for k in ks],marker="o",lw=1.5,ms=4,label=label,c=color)
        a.plot(ks[:-1],[100*float(r[balanced,.01,k][metric]) for k in ks[:-1]],marker="s",lw=1,ms=3,ls="--",c=color)
        b.plot(eps,[100*float(r[full,e,1][metric]) for e in eps],marker="o",lw=1.5,ms=4,c=color)
        hs=[5,10,20,30]
        c.plot(hs,[100*float(r[f"fixed_first_{h}_tokens",.01,1][metric]) for h in hs],marker="o",lw=1.5,ms=4,c=color)
    a.set_yscale("log")
    a.set_xticks(ks)
    a.set_xlabel("Number of sampled suffixes, K")
    a.set_ylabel("Acceptance (%)")
    a.set_title("A   All-K at 0.01",loc="left")
    a.grid(axis="y",which="both")
    a.legend(frameon=False,fontsize=7,loc="upper right")
    b.set_xscale("log")
    b.set_xticks(eps,[f"{e:g}" for e in eps],rotation=30)
    b.set_xlabel("Per-token threshold")
    b.set_title("B   Individual suffixes",loc="left")
    c.set_xticks([5,10,20,30])
    c.set_xlabel("First H tokens scored")
    c.set_title("C   Fixed scoring length",loc="left")
    for ax in (b,c): ax.grid(axis="y")
    fig.legend([Line2D([],[],c=".25",ls="-"),Line2D([],[],c=".25",ls="--")],
               ["Archived suffixes","Balanced length bins and EOS (A)"],
               loc="outside lower center",ncols=2,frameon=False,fontsize=7.5)
    finalize(fig,out,"suffix-acceptance")


def geometry(tables,out,repeated):
    changes = read(tables/("geometry_repeated_changes.csv" if repeated else "geometry_changes.csv"))
    corr = read(tables/("geometry_repeated_correlations.csv" if repeated else "geometry_correlations.csv"))
    fig,(a,b)=plt.subplots(1,2,figsize=(7.7,2.9),width_ratios=[1,1.4],layout="constrained")
    for j,metric in enumerate(("cosine","js_nats")):
        row=next(x for x in changes if x["seed"]=="mean" and x["metric"]==metric)
        lo,mid,hi=[float(row[k]) for k in ("ci95_low","nextlat_minus_ntp","ci95_high")]
        a.hlines(j,lo,hi,color=COLORS[j],lw=1.5)
        a.scatter(mid,j,color=COLORS[j],s=25)
    a.set_yticks([0,1],["Cosine distance","JS divergence"])
    a.set_ylim(1.5,-.5)
    a.axvline(0,ls="--",c=".55",lw=.8)
    a.set_xlabel("Mean NextLat − NTP")
    a.set_title("A   Paired change",loc="left")
    groups=("gpt","nextlat","paired_deltas")
    settings=("unadjusted","partial") if repeated else ("unadjusted",)
    for k,adjust in enumerate(settings):
        for j,g in enumerate(groups):
            r=next(x for x in corr if x["seed"]=="mean" and x["adjustment"]==adjust and x["comparison"]==g)
            lo,mid,hi=[float(r[x]) for x in ("ci95_low","spearman","ci95_high")]
            pos=j + .20*(k-.5 if repeated else 0)
            b.hlines(pos,lo,hi,color=COLORS[k],lw=1.5)
            b.scatter(mid,pos,color=COLORS[k],s=24,label=("Raw","Adjusted")[k] if j==0 else None)
            for seed in SEEDS:
                rr=next(x for x in corr if x["seed"]==str(seed) and x["adjustment"]==adjust and x["comparison"]==g)
                b.scatter(float(rr["spearman"]),pos+.062,c=COLORS[k],s=8,alpha=.55)
    b.axvline(0,ls="--",c=".55",lw=.8)
    b.set_yticks(range(3),["NTP","NextLat","Paired changes"])
    b.set_ylim(2.5,-.5)
    b.set_xlabel("Spearman ρ")
    b.set_title("B   Cosine–JS association",loc="left")
    if repeated: b.legend(frameon=False,loc="lower right")
    for ax in (a,b): ax.grid(axis="x")
    finalize(fig,out,"geometry-behavior-matched" if repeated else "geometry-behavior-original")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    z=p.parse_args().root
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"grid.alpha":.24,"grid.linewidth":.55,
                         "axes.linewidth":.65,"pdf.fonttype":42,"svg.fonttype":"none"})
    tables,out,raw=z/"tables",z/"figures",z/"raw"
    suffix(tables,out)
    geometry(tables,out,False)
    rank_rows=[json.loads(x.read_text()) for x in sorted(raw.glob("rank-*.json"))]
    if len(rank_rows)==6:
        rank(raw,tables,out,{(d["seed"],d["arm"]):d for d in rank_rows})
    if (tables/"geometry_repeated_correlations.csv").is_file():
        geometry(tables,out,True)
