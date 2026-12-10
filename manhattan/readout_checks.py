"""Compare matched native scores, head-only refits and activation swaps."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from manhattan.compression import LENGTHS
from manhattan.data import graph_data, routes, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.information_data import RESERVED_ROUTES
from manhattan.readout_interventions import as_accuracy, pair_margins, prefix_outputs, swap_direction
from manhattan.turn_probe import examples, input_digest


def read_cases(path):
    return json.loads(path.read_text())


def with_candidates(cases, device):
    rows, turns = examples(cases)
    return rows, torch.tensor(turns, device=device)


def validation_routes(cache, manifest, test, count):
    blocked_origins = {pair[side][0] for pair in test["pairs"] for side in ("left", "right")}
    unique, selected = set(), []
    for route in routes(cache, manifest["eval_shard"]):
        route = tuple(route)
        if route in unique:
            continue
        unique.add(route)
        if len(unique) > RESERVED_ROUTES:
            break
        if len(unique) <= 512 or route[0] in blocked_origins or len(route) > manifest["block_size"]:
            continue
        selected.append(route)
        if len(selected) == count:
            return selected
    raise ValueError("Insufficient reserved validation routes.")


@torch.no_grad()
def fit_features(core, fabric, packed, indices):
    states, labels = [], []
    for index in np.array_split(indices, (len(indices) + 3) // 4):
        tokens = torch.from_numpy(packed[index].astype(np.int64)).to(fabric.device)
        with fabric.autocast():
            _, hidden = core(tokens[:, :-1], return_hidden_states=True)
        # Match the training loss over each packed block and cache the frozen features.
        states.append(hidden.flatten(0, 1))
        labels.append(tokens[:, 1:].reshape(-1))
    return torch.cat(states), torch.cat(labels)


def refit_head(core, fabric, packed, indices, epochs):
    state, label = fit_features(core, fabric, packed, indices)
    head = torch.nn.Parameter(core.lm_head.weight.detach().clone())
    optimizer = torch.optim.AdamW([head], lr=0.0003, weight_decay=0.0)
    generator = torch.Generator().manual_seed(708)
    for _ in range(epochs):
        order = torch.randperm(len(label), generator=generator).to(fabric.device)
        for batch in order.split(2048):
            optimizer.zero_grad(set_to_none=True)
            with fabric.autocast():
                logits = F.linear(state[batch].to(head.dtype), head)
                loss = F.cross_entropy(logits, label[batch])
            loss.backward()
            optimizer.step()
    if not torch.isfinite(head).all():
        raise RuntimeError("Head refit is not finite.")
    return head.detach()


@torch.no_grad()
def validation_scores(core, fabric, validate, eos, head):
    losses = [0.0, 0.0]
    correct = [0, 0]
    count = 0
    for start in range(0, len(validate), 16):
        sequences = validate[start:start + 16]
        length = max(map(len, sequences))
        tokens = torch.tensor([list(seq) + [eos] * (length - len(seq)) for seq in sequences],
                              device=fabric.device)
        keep = torch.arange(length - 1, device=fabric.device)[None, :] < torch.tensor(
            [len(seq) - 1 for seq in sequences], device=fabric.device)[:, None]
        labels = tokens[:, 1:][keep]
        with fabric.autocast():
            _, hidden = core(tokens[:, :-1], return_hidden_states=True)
            states = hidden[keep]
            scores = [F.linear(states.to(weight.dtype), weight).float()
                      for weight in (core.lm_head.weight, head)]
        for i, logits in enumerate(scores):
            losses[i] += float(F.cross_entropy(logits, labels, reduction="sum"))
            correct[i] += int((logits.argmax(-1) == labels).sum())
        count += len(labels)
    return {name: {"nll": losses[i] / count, "top1": correct[i] / count, "targets": count}
            for i, name in enumerate(("native", "refit"))}


@torch.no_grad()
def rescore(core, fabric, cases, eos, head, turns, batch_size):
    raw = {}
    for length in LENGTHS:
        rows, candidates = with_candidates(cases[str(length)], fabric.device)
        native, states = prefix_outputs(core, fabric, rows, eos, batch_size,
                                        layer=core.transformer.norm)
        with fabric.autocast():
            refit = F.linear(states.to(head.dtype), head).float()
        raw[length - 1] = {
            "native": pair_margins(native, candidates),
            "native_turn_only": pair_margins(native, candidates, turns),
            "refit": pair_margins(refit, candidates),
        }
    return raw


def summarize(results):
    arms = {(row["seed"], row["arm"]): row for row in results}
    seeds = sorted({row["seed"] for row in results})
    count = len(results[0]["effect"])
    samples = np.random.default_rng(983).integers(count, size=(10_000, count))

    def interval(values):
        mean = values.mean(axis=0)
        return {"estimate": float(mean.mean()), "by_seed": values.mean(axis=1).tolist(),
                "ci95_fixed_seeds": np.quantile(mean[samples].mean(axis=1), [0.025, 0.975]).tolist()}

    gaps = {}
    for length in LENGTHS:
        key = length - 1
        raw = {}
        for method in ("native", "native_turn_only", "refit"):
            scores = np.array([[arms[seed, arm]["margins"][key][method] for arm in ("gpt", "nextlat")]
                               for seed in seeds])
            accuracy = ((scores > 0) + 0.5 * (scores == 0)).mean(axis=-1)
            raw[method] = (accuracy[:, 1] - accuracy[:, 0]) * 100
        gaps[key] = {
            **{method: interval(value) for method, value in raw.items()},
            "normalization_gap_change_pp": interval(raw["native_turn_only"] - raw["native"]),
            "refit_gap_change_pp": interval(raw["refit"] - raw["native"]),
        }

    effects = {arm: np.array([arms[seed, arm]["effect"] for seed in seeds]) for arm in ("gpt", "nextlat")}
    return {
        "nextlat_minus_ntp_pp": gaps,
        "swap_effect_beyond_random_nats": {
            **{arm: interval(values) for arm, values in effects.items()},
            "nextlat_minus_ntp": interval(effects["nextlat"] - effects["gpt"]),
        },
    }


def run(args):
    heldout = read_cases(args.prior / "inputs.json")
    fitted = read_cases(args.probe / "fit_cases.json")
    probe = read_cases(args.probe / "summary.json")
    prior = read_cases(args.prior / "summary.json")
    eval_hash = hashlib.sha256((args.data / "evaluation.json").read_bytes()).hexdigest()
    if not (input_digest(heldout) == prior["inputs_sha256"] == probe["test_inputs_sha256"]
            and input_digest(fitted) == probe["fit_cases_sha256"]
            and prior["original_evaluation_sha256"] == eval_hash):
        raise ValueError("Original evaluation or fitted pairs have changed.")
    manifest = read_cases(args.data / "manifest.json")
    _, graph = graph_data(args.cache)
    turns = sorted({token for neighbors in graph.values() for token in neighbors})
    packed = np.load(args.data / "train.npy", mmap_mode="r")
    if packed.shape != (manifest["blocks"], manifest["block_size"]) or args.fit_blocks > len(packed):
        raise ValueError("Refit requires the original packed training data.")
    indices = np.random.default_rng(325).choice(len(packed), args.fit_blocks, replace=False)
    validate = validation_routes(args.cache, manifest, heldout, args.validation_routes)
    eos = manifest["eos"]
    commit = verify_upstream()
    metadata = {
        "heldout_sha256": prior["inputs_sha256"], "direction_fit_sha256": probe["fit_cases_sha256"],
        "validation_sha256": input_digest(validate), "fit_blocks_sha256": input_digest(indices.tolist()),
        "refit_blocks": args.fit_blocks, "refit_epochs": args.epochs, "refit_lr": 0.0003,
        "heldout_pairs": len(heldout["pairs"]), "validation_routes": len(validate),
        "random_controls": args.random_controls, "turn_tokens": turns, "seed_order": args.seeds,
    }
    print("READOUT_INPUTS", json.dumps(metadata), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    original = {(row["seed"], row["arm"]): row for row in prior["results"]}
    for seed in args.seeds:
        for arm in ("gpt", "nextlat"):
            model, fabric, settings, _ = load_checkpoint(
                args.root / f"seed-{seed}" / arm, manifest, eval_hash, commit)
            if (settings["seed"], settings["algorithm"], settings["steps"]) != (
                seed, arm, original[seed, arm]["step"]
            ):
                raise ValueError("Readout tests require the original trained checkpoints.")
            core = model.model.module
            print(f"READOUT_MODEL seed={seed} arm={arm} device={fabric.device}", flush=True)
            head = refit_head(core, fabric, packed, indices, args.epochs)
            score = rescore(core, fabric, heldout["cases"], eos, head,
                            torch.tensor(turns, device=fabric.device), args.batch_size)
            match = {key: {name: as_accuracy(value) for name, value in values.items()}
                     for key, values in score.items()}
            for key, values in match.items():
                expected = original[seed, arm]["continuations_by_shared_turns"][str(key)]
                if abs(values["native"] - expected["final_turn_accuracy"]) > 0.005:
                    raise ValueError("Native rescoring did not reproduce the original test.")
            print("READOUT_SCORES", json.dumps({"seed": seed, "arm": arm, "scores": match}), flush=True)
            hardest = str(max(LENGTHS))
            intervention, effect = swap_direction(
                core, fabric, with_candidates(fitted[hardest], fabric.device),
                with_candidates(heldout["cases"][hardest], fabric.device),
                eos, args.batch_size, args.random_controls)
            row = {
                "seed": seed, "arm": arm, "step": settings["steps"], "device": str(fabric.device),
                "scores_by_shared_turns": match, "ordinary_validation": validation_scores(
                    core, fabric, validate, eos, head),
                "middle_layer_intervention": intervention,
            }
            margins = {key: {name: value.tolist() for name, value in values.items()}
                       for key, values in score.items()}
            payload = {**row, "margins": margins, "effect": effect}
            write_json(args.out / f"seed-{seed}-{arm}.json", payload)
            results.append(payload)
            print("READOUT_RESULT", json.dumps(row), flush=True)
            del core, model, fabric, head, score
    write_json(args.out / "summary.json", {
        **metadata, "comparisons": summarize(results),
        "results": [{k: v for k, v in row.items() if k not in ("margins", "effect")} for row in results],
    })
    print("READOUT_COMPLETE", args.out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "prior", "probe", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-blocks", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--validation-routes", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--random-controls", type=int, default=4)
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    if min(args.fit_blocks, args.epochs, args.validation_routes, args.batch_size, args.random_controls) < 1:
        parser.error("All budgets must be positive.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique seeds.")
    run(args)


if __name__ == "__main__":
    main()
