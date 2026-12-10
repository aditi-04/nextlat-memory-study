"""Check held-out route pairs and evaluate a saved final Manhattan checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import lightning as L
import torch

from manhattan.data import graph_data, write_json
from manhattan.train import build, evaluate, verify_upstream


def follow_turns(graph, node, goal, eos, tokens):
    """Return the last valid node and the zero-based position of any illegal token."""
    for index, token in enumerate(tokens):
        if token == eos:
            if node != goal or index != len(tokens) - 1:
                return node, index
            break
        if token not in graph[node]:
            return node, index
        node = graph[node][token]
    return node, None


def verify_pairs(evaluation, graph, eos):
    for kind in ("same", "different"):
        for index, pair in enumerate(evaluation[kind]):
            left, right = pair["left"], pair["right"]
            goal = left[1]
            if left == right or len(left) != len(right) or goal != right[1] or left[-1] != right[-1]:
                raise ValueError(f"{kind} pair {index} does not have matched distinct histories.")
            for side in ("left", "right"):
                prefix = pair[side]
                node, failure = follow_turns(graph, prefix[0], goal, eos, prefix[2:])
                if failure is not None or node != pair[side + "_node"]:
                    raise ValueError(f"{kind} pair {index} has an incorrect {side} route trace.")
            a, b = pair["left_node"], pair["right_node"]
            if (a == b) != (kind == "same"):
                raise ValueError(f"{kind} pair {index} has inconsistent endpoints.")
            if kind == "different":
                for node, alternate, side in ((a, b, "left"), (b, a, "right")):
                    suffix = pair[side + "_suffix"]
                    _, invalid = follow_turns(graph, node, goal, eos, suffix)
                    _, invalid_alt = follow_turns(graph, alternate, goal, eos, suffix)
                    if invalid is not None or len(suffix) < 2 or invalid_alt != len(suffix) - 1:
                        raise ValueError(f"Different pair {index} has an invalid {side} test suffix.")


def load_checkpoint(run, manifest, evaluation_sha256, upstream_commit, *, step=None, device=None):
    result = json.loads((run / "results.json").read_text())
    settings = json.loads((run / "settings.json").read_text())
    if (
        result["status"] != "completed"
        or any(result.get(key) != value for key, value in settings.items())
        or settings["data"] != manifest
        or settings["upstream_commit"] != upstream_commit
        or settings["evaluation_sha256"] != evaluation_sha256
    ):
        raise ValueError("Checkpoint, upstream source, or evaluation data differ from the completed run.")

    torch.set_num_threads(2)
    accelerator = device or settings["device"]
    cuda = accelerator == "cuda"
    fabric = L.Fabric(accelerator=accelerator, devices=1,
                      precision="bf16-mixed" if cuda else "32-true")
    fabric.launch()
    model = build(SimpleNamespace(**settings), manifest, fabric)
    stage = settings["steps"] if step is None else step
    if str(stage) not in result["checkpoints"]:
        raise ValueError(f"Step {stage} is absent from the recorded training milestones.")
    saved = torch.load(run / f"step-{stage:07d}.pt", map_location="cpu", weights_only=True)
    if saved["step"] != stage:
        raise ValueError("The checkpoint has the wrong training step.")
    model.model.module.load_state_dict(saved["model"])
    model.eval()
    return model, fabric, settings, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()

    evaluation_bytes = (args.data / "evaluation.json").read_bytes()
    manifest = json.loads((args.data / "manifest.json").read_text())
    evaluation = json.loads(evaluation_bytes)
    _, graph = graph_data(args.cache)
    eos = manifest["eos"]
    verify_pairs(evaluation, graph, eos)
    model, fabric, settings, result = load_checkpoint(
        args.run, manifest, hashlib.sha256(evaluation_bytes).hexdigest(), verify_upstream()
    )
    stage = settings["steps"]

    details = {"same": [], "different": []}
    metrics = evaluate(model, evaluation, graph, eos, fabric, settings["suffix_samples"], details)
    previous = result["checkpoints"][str(stage)]
    for key, value in metrics.items():
        if abs(value - previous[key]) > 1e-6:
            print(f"MANHATTAN_REEVALUATION_DELTA {key}: {previous[key]} -> {value}", flush=True)
    for pair, record in zip(evaluation["same"], details["same"]):
        for sample in record.get("samples", []):
            _, failure = follow_turns(graph, pair["left_node"], pair["left"][1], eos, sample["tokens"])
            sample["first_illegal_token"] = failure
    write_json(args.run / "diagnostics.json", {
        "seed": settings["seed"], "algorithm": settings["algorithm"], "step": stage,
        "evaluation_sha256": settings["evaluation_sha256"], "metrics": metrics, **details,
    })
    print("MANHATTAN_DIAGNOSTICS_COMPLETE", args.run, flush=True)


if __name__ == "__main__":
    main()
