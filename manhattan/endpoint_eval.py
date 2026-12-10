"""Evaluate a trained Manhattan model on the fixed unseen endpoint cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from manhattan.data import graph_data
from manhattan.diagnostics import load_checkpoint, verify_upstream

FROZEN_INPUTS = Path(__file__).resolve().parents[1] / Path("research/manhattan/30-run-evidence/raw/route-generalization/inputs.json")
FROZEN_INPUTS_HASH = "d105fe7de4876dd8400058927ad5de084043c6eec9dbaecee12ce8b481d004c5"
HORIZON = 128
BATCH_SIZE = 32


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_pairs(root):
    original = json.loads(FROZEN_INPUTS.read_text())
    canonical = json.dumps(original, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != FROZEN_INPUTS_HASH:
        raise ValueError("Frozen generalization input digest differs from the archived cohort.")
    training_hash = digest_file(root / "data/train.npy")
    if training_hash != original["training_sha256"]:
        raise ValueError("Prepared training array differs from the cohort's reference training data.")
    pairs = [row["cases"]["random_walk"]["prefix"][:2] for row in original["matched"]]
    if len(pairs) != 1000 or len({tuple(pair) for pair in pairs}) != 1000:
        raise ValueError("Expected 1,000 distinct unseen origin-destination pairs.")
    payload = {
        "frozen_inputs_sha256": FROZEN_INPUTS_HASH,
        "training_sha256": training_hash,
        "pairs": pairs,
    }
    (root / "heldout-pairs.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"VERIFIED_FIXED_PAIRS count={len(pairs)} training_sha256={training_hash}", flush=True)


def score_route(tokens, graph, eos, pad):
    node, destination, *continuation = tokens
    ever_reached = node == destination
    for token in continuation:
        if token == pad:
            continue
        if token == eos:
            return ever_reached, node == destination, True
        outgoing = graph.get(node, {})
        if token not in outgoing:
            return ever_reached, False, False
        node = outgoing[token]
        ever_reached |= node == destination
    return ever_reached, False, True


def greedy_generate(core, fabric, prefix, eos):
    tokens = prefix
    ended = torch.zeros(prefix.size(0), dtype=torch.bool, device=prefix.device)
    with fabric.autocast():
        for _ in range(HORIZON):
            next_token = core(tokens)[:, -1, :].argmax(dim=-1)
            next_token = torch.where(ended, eos, next_token)
            tokens = torch.cat((tokens, next_token[:, None]), dim=1)
            ended |= next_token == eos
            if ended.all().item():
                break
    return tokens


@torch.inference_mode()
def evaluate(root, run, seed, arm):
    manifest = json.loads((root / "data/manifest.json").read_text())
    evaluation_hash = digest_file(root / "data/evaluation.json")
    pair_file = root / "heldout-pairs.json"
    pairs = json.loads(pair_file.read_text())["pairs"]
    meta, graph = graph_data(root / "cache")
    eos = manifest["eos"]
    pad = meta["word_to_id"].get("<pad>", 0)
    model, fabric, settings, _ = load_checkpoint(
        run, manifest, evaluation_hash, verify_upstream(), step=5645, device="cuda"
    )
    if (settings["seed"], settings["algorithm"], settings["steps"]) != (seed, arm, 5645):
        raise ValueError("Checkpoint does not match the requested model, seed and update budget.")
    core = model.model.module
    scores = []
    for offset in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[offset:offset + BATCH_SIZE]
        prefix = torch.tensor(batch, dtype=torch.long, device=fabric.device)
        generated = greedy_generate(core, fabric, prefix, eos)
        for pair, tokens in zip(batch, generated.cpu().tolist()):
            if tokens[:2] != pair:
                raise ValueError("Generated sequence does not preserve the requested endpoints.")
            reached, strict, valid = score_route(tokens, graph, eos, pad)
            scores.append({
                "pair": pair,
                "destination_reached": reached,
                "destination_plus_eos": strict,
                "valid_route": valid,
            })
        if len(scores) % 256 == 0 or len(scores) == len(pairs):
            print(f"EVALUATION_PROGRESS arm={arm} seed={seed} {len(scores)}/{len(pairs)}", flush=True)
    if len(scores) != len(pairs):
        raise ValueError("Incomplete evaluation.")
    rates = {
        key: sum(row[key] for row in scores) / len(scores)
        for key in ("destination_reached", "destination_plus_eos", "valid_route")
    }
    report = {
        "seed": seed, "arm": arm, "step": 5645, "n": len(scores),
        "pairs_sha256": digest_file(pair_file), "max_new_tokens": HORIZON,
        "rates": rates, "cases": scores,
    }
    temporary = run / "endpoint-generalization.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(run / "endpoint-generalization.json")
    print("EVALUATION_COMPLETE " + json.dumps(rates), flush=True)

    reports = [
        root / f"seed-{match_seed}" / match_arm / "endpoint-generalization.json"
        for match_seed in (1234, 1235, 1236)
        for match_arm in ("gpt", "nextlat")
    ]
    if all(path.is_file() for path in reports):
        from manhattan.compare_endpoint_results import compare
        compare(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=("gpt", "nextlat"))
    args = parser.parse_args()
    if args.run is None:
        prepare_pairs(args.root)
    elif args.seed is not None and args.arm is not None:
        evaluate(args.root, args.run, args.seed, args.arm)
    else:
        parser.error("--run also requires --seed and --arm.")


if __name__ == "__main__":
    main()
