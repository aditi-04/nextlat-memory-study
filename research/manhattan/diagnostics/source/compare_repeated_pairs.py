"""Compare geometry and behavior controlling fixed destination, turn and length."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path

import numpy as np

from behavioral_diagnostics import (
    CFG, ARMS, SEEDS, contrast_rows, csv_out, geometry_features, geometry_metrics,
    get_graph, load,
)


def main(directory, graph_file, out):
    pair_path = directory / "repeated_destination_pairs.json"
    digest = hashlib.sha256(pair_path.read_bytes()).hexdigest()
    metadata = geometry_features(load(pair_path)["same"], get_graph(graph_file))
    n = len(metadata)
    vals = np.empty((len(SEEDS),len(ARMS),n,2))
    raw = []
    for i, seed in enumerate(SEEDS):
        for j, arm in enumerate(ARMS):
            x = load(directory / f"geometry-{seed}-{arm}.json")
            assert (x["seed"],x["arm"],x["steps"],x["pairs_sha256"]) == (seed,arm,CFG["steps"],digest)
            assert len(x["records"]) == n and x["dtype"] == "float32"
            for k, y in enumerate(x["records"]):
                assert y["pair"] == k
                vals[i,j,k] = [y["cosine"], y["js_nats"]]
                raw.append({"seed":seed,"arm":arm,**metadata[k],**y})
    # Resample paired histories within each selected destination to keep
    # both checkpoint comparisons and destination counts fixed.
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    dest = np.array([m["goal"] for m in metadata])
    groups = [np.flatnonzero(dest==d) for d in np.unique(dest)]
    draws = np.concatenate([rng.choice(g, (CFG["bootstrap_replicates"],len(g))) for g in groups],axis=1)
    stats = geometry_metrics(metadata,vals,draws)
    changes = []
    for j, metric in enumerate(("cosine","js_nats")):
        changes.extend(contrast_rows(vals[:,:,:,j],draws,{"metric":metric}))
    csv_out(out/"geometry_repeated_pairs.csv",raw)
    csv_out(out/"geometry_repeated_correlations.csv",stats)
    csv_out(out/"geometry_repeated_changes.csv",changes)
    print("REPEATED_GEOMETRY_VERIFIED", n, len(groups), digest)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--graph",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    main(a.raw,a.graph,a.out)
