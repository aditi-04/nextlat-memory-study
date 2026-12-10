"""Score fixed new held-out pairs using existing final NTP and NextLat checkpoints."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import torch

from manhattan.data import graph_data, write_json
from manhattan.diagnostics import follow_turns, load_checkpoint, verify_upstream
from manhattan.train import prediction_states


@torch.inference_mode()
def run(root, pair_path, out, seed, arm, threads):
    raw = pair_path.read_bytes()
    pairs = json.loads(raw)["same"]
    manifest = json.loads((root / "data/manifest.json").read_text())
    ev = hashlib.sha256((root / "data/evaluation.json").read_bytes()).hexdigest()
    model, fabric, settings, _ = load_checkpoint(root / f"seed-{seed}" / arm, manifest,
                                                ev, verify_upstream(), device="cpu")
    torch.set_num_threads(threads)
    assert settings["steps"] == 5645 and settings["seed"] == seed and settings["algorithm"] == arm
    _, graph = graph_data(root / "cache")
    eos = manifest["eos"]
    rows = []
    for offset in range(0, len(pairs), 32):
        group = pairs[offset:offset+32]
        prefixes = []
        for pair in group:
            left, right = pair["left"], pair["right"]
            assert left != right and len(left) == len(right) and left[1] == right[1] and left[-1] == right[-1]
            assert pair["left_node"] == pair["right_node"]
            for prefix in (left,right):
                node, invalid = follow_turns(graph, prefix[0], prefix[1], eos, prefix[2:])
                assert invalid is None and node == pair["left_node"]
                prefixes.append(prefix)
        width = max(map(len,prefixes))
        ids = torch.tensor([p + [eos]*(width-len(p)) for p in prefixes])
        last = torch.tensor([len(p)-1 for p in prefixes])
        model_core = model.model.module
        with fabric.autocast():
            hidden = prediction_states(model_core, ids)[torch.arange(len(ids)), last]
            logp = model_core.lm_head(hidden).float().log_softmax(-1)
        hidden = hidden.float().reshape(-1,2,settings["width"])
        cosine = 1 - torch.nn.functional.cosine_similarity(hidden[:,0],hidden[:,1],dim=-1)
        logp = logp.reshape(len(group),2,-1)
        mix = torch.logsumexp(logp,dim=1,keepdim=True)-torch.log(torch.tensor(2.0))
        js = (logp.exp()*(logp-mix)).sum(-1).mean(-1)
        rows.extend({"pair": offset+i, "cosine": c, "js_nats": s}
                    for i,(c,s) in enumerate(zip(cosine.tolist(),js.tolist())))
    out.mkdir(parents=True,exist_ok=True)
    dest = out / f"geometry-{seed}-{arm}.json"
    tmp = dest.with_suffix(".tmp")
    write_json(tmp, {"seed":seed,"arm":arm,"steps":settings["steps"],"device":"cpu","dtype":"float32",
                     "pairs_sha256":hashlib.sha256(raw).hexdigest(),"records":rows})
    tmp.replace(dest)
    print("REPEATED_PAIR_GEOMETRY_COMPLETE", dest, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pair-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(1234,1235,1236), required=True)
    p.add_argument("--arm", choices=("gpt","nextlat"), required=True)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    run(a.root,a.pair_file,a.out,a.seed,a.arm,a.threads)
