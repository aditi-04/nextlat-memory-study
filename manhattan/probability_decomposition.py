"""Account for the matched-turn ranking gap and audit ordinary legal-turn preferences."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.compression import LENGTHS
from manhattan.data import graph_data, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.readout_checks import validation_routes
from manhattan.readout_interventions import as_accuracy, pair_margins, prefix_outputs
from manhattan.route_preference import annotate, interval, ordinary_prefixes
from manhattan.turn_probe import examples, input_digest


COMPONENTS = ("turn_token_mass", "legality_group_mass", "within_legality_group_share")


def turn_groups(logits, nodes, graph, turns):
    directions = logits[:, turns]
    legal = torch.tensor([[turn in graph[node] for turn in turns] for node in nodes],
                        device=logits.device)
    log_turn = directions.logsumexp(1)
    log_legal = directions.masked_fill(~legal, -torch.inf).logsumexp(1)
    log_illegal = directions.masked_fill(legal, -torch.inf).logsumexp(1)
    return directions, legal, log_turn, log_legal, log_illegal


def matched_parts(logits, candidates, decisions, graph, turns):
    nodes = [node for decision in decisions for node in decision["states"]]
    _, _, log_turn, log_legal, log_illegal = turn_groups(logits, nodes, graph, turns)
    row = torch.arange(len(nodes), device=logits.device)
    candidate = logits[row, candidates.repeat_interleave(2)]
    # In each comparison the candidate belongs to the legal group on side 0
    # and to the illegal group on side 1. Both selected groups have support.
    group = torch.where(row.remainder(2) == 0, log_legal, log_illegal)
    terms = torch.stack((
        log_turn - logits.logsumexp(1),
        group - log_turn,
        candidate - group,
    ), dim=-1).reshape(-1, 2, len(COMPONENTS))
    margins = (terms[:, 0] - terms[:, 1]).reshape(-1, 2, len(COMPONENTS)).double()
    exact = pair_margins(logits, candidates)
    torch.testing.assert_close(margins.sum(-1), exact.double(), atol=2e-5, rtol=0)
    # Retain exact native ties after the small floating-point cancellation above.
    margins[..., -1] = exact.double() - margins[..., :2].sum(-1)
    torch.testing.assert_close(margins.sum(-1).sign(), exact.double().sign(), atol=0, rtol=0)
    exact_parts = {
        "log_legal_mass_given_turn_on_legal_history": (log_legal[::2] - log_turn[::2]).reshape(-1, 2),
        "log_illegal_mass_given_turn_on_illegal_history": (log_illegal[1::2] - log_turn[1::2]).reshape(-1, 2),
        "log_candidate_share_on_legal_history": (candidate[::2] - log_legal[::2]).reshape(-1, 2),
        "log_candidate_share_on_illegal_history": (candidate[1::2] - log_illegal[1::2]).reshape(-1, 2),
    }
    return margins.tolist(), {name: value.tolist() for name, value in exact_parts.items()}, as_accuracy(exact)


def ordinary_metrics(logits, targets, nodes, graph, turns):
    directions, legal, log_turn, log_legal, _ = turn_groups(logits, nodes, graph, turns)
    target = torch.tensor(targets, device=logits.device)
    row = torch.arange(len(nodes), device=logits.device)
    predicted = directions.masked_fill(~legal, -torch.inf).argmax(1)
    top = torch.tensor(turns, device=logits.device)[predicted]
    return {
        "legal_mass_given_turn_pp": ((log_legal - log_turn).exp() * 100).tolist(),
        "recorded_turn_nll_given_legal_nats": (log_legal - logits[row, target]).tolist(),
        "recorded_turn_top1_given_legal_pp": ((target == top).float() * 100).tolist(),
    }


def score(margin):
    return ((margin > 0) + 0.5 * (margin == 0)) * 100


def ranking_contributions(before, after):
    """Allocate the score change by averaging component substitutions in all orders."""
    count = len(COMPONENTS)
    hybrids = {}
    for mask in range(1 << count):
        select = [bool(mask & (1 << index)) for index in range(count)]
        hybrids[mask] = score(np.where(select, after, before).sum(-1))
    changes = np.zeros_like(before)
    orders = list(permutations(range(count)))
    for order in orders:
        mask = 0
        for part in order:
            new = mask | (1 << part)
            changes[..., part] += (hybrids[new] - hybrids[mask]) / len(orders)
            mask = new
    np.testing.assert_allclose(changes.sum(-1), hybrids[mask] - hybrids[0], atol=1e-10)
    return changes


def summary(rows, choices):
    keys = sorted({row["seed"] for row in rows})
    lookup = {(row["seed"], row["arm"]): row for row in rows}
    arms = ("gpt", "nextlat")
    rng = np.random.default_rng(828)
    parts = {arm: np.array([lookup[k, arm]["margins"] for k in keys]) for arm in arms}
    n_pairs = parts["gpt"].shape[1]
    samples = rng.integers(n_pairs, size=(10_000, n_pairs))

    def describe(before, after, draws):
        # Rows retain the matched training seeds and the independent route clusters.
        delta = after - before
        return {
            "means": {"gpt": float(before.mean()), "nextlat": float(after.mean())},
            "nextlat_minus_ntp": {
                **interval(delta.mean(), delta.mean(0)[draws].mean(1)),
                "by_seed": delta.mean(1).tolist(),
            },
        }

    rank_changes = ranking_contributions(parts["gpt"], parts["nextlat"])
    matched = {}
    for i, name in enumerate(COMPONENTS):
        contribution = rank_changes[..., i].mean(2)
        matched[name] = {
            "log_margin_nats": describe(*(parts[arm][..., i].mean(2) for arm in arms), samples),
            "ranking_attribution_pp": {
                **interval(contribution.mean(), contribution.mean(0)[samples].mean(1)),
                "by_seed": contribution.mean(1).tolist(),
            },
        }
    for name, transform in (("total_margin_nats", lambda x: x.sum(-1)),
                            ("ranking_accuracy_pp", lambda x: score(x.sum(-1)))):
        matched[name] = describe(*(transform(parts[arm]).mean(2) for arm in arms), samples)
    terms = {}
    for name in rows[0]["selected_log_terms"]:
        vals = {arm: np.array([lookup[k, arm]["selected_log_terms"][name] for k in keys]).mean(2)
                for arm in arms}
        terms[name] = describe(vals["gpt"], vals["nextlat"], samples)
    ordinary = {}
    multiple = np.asarray(choices) >= 2
    for name in rows[0]["ordinary"]:
        selected = np.ones(len(choices), dtype=bool) if name == "legal_mass_given_turn_pp" else multiple
        metrics = {arm: np.array([lookup[k, arm]["ordinary"][name] for k in keys])[:, selected]
                   for arm in arms}
        count = int(selected.sum())
        draws = rng.integers(count, size=(10_000, count))
        ordinary[name] = {"routes": count, **describe(metrics["gpt"], metrics["nextlat"], draws)}
    return {"matched": matched, "selected_log_terms": terms, "ordinary": ordinary}


def run(args):
    heldout = json.loads((args.prior / "inputs.json").read_text())
    prior = json.loads((args.prior / "summary.json").read_text())
    graph_summary = json.loads((args.graph_results / "summary.json").read_text())
    eval_hash = hashlib.sha256((args.data / "evaluation.json").read_bytes()).hexdigest()
    if (input_digest(heldout), eval_hash) != (prior["inputs_sha256"], prior["original_evaluation_sha256"]):
        raise ValueError("Original matched evaluation differs from the saved run.")
    if graph_summary["original_input_sha256"] != prior["inputs_sha256"]:
        raise ValueError("Street-graph results and matched inputs belong to different studies.")
    manifest = json.loads((args.data / "manifest.json").read_text())
    _, graph = graph_data(args.cache)
    eos = manifest["eos"]
    turn_tokens = sorted({turn for neighbors in graph.values() for turn in neighbors})
    length = max(LENGTHS)
    cases = heldout["cases"][str(length)]
    decisions = annotate(cases, graph, eos)
    rows, candidate_ids = examples(cases)
    if candidate_ids != [d["turn"] for d in decisions]:
        raise ValueError("Candidate order differs between graph and checkpoint evaluations.")

    ordinary = ordinary_prefixes(args.cache, manifest, heldout, graph, graph_summary["ordinary_routes"])
    if input_digest(ordinary) != graph_summary["ordinary_sha256"]:
        raise ValueError("Ordinary route prefixes differ from the saved graph diagnostic.")
    sampled_routes = validation_routes(args.cache, manifest, heldout, len(ordinary))
    targets, nodes = [], []
    for (prefix, node), route in zip(ordinary, sampled_routes, strict=True):
        target = route[len(prefix)]
        if route[:len(prefix)] != prefix or target not in graph[node]:
            raise ValueError("A validation target is inconsistent with the route prefix.")
        targets.append(target)
        nodes.append(node)
    choices = [len(graph[node]) for node in nodes]
    if max(choices) < 2:
        raise ValueError("Ordinary validation requires routes with a genuine legal choice.")
    details = {
        "matched_pairs": len(cases), "shared_turns": length - 1,
        "matched_sha256": prior["inputs_sha256"], "ordinary_sha256": input_digest(ordinary),
        "ordinary_routes": len(ordinary), "ordinary_multiple_legal_turns": sum(v >= 2 for v in choices),
        "seed_order": args.seeds,
    }
    print("DECOMPOSITION_INPUTS", json.dumps(details), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    original = {(r["seed"], r["arm"]): r for r in prior["results"]}
    commit = verify_upstream()
    results = []
    for seed in args.seeds:
        for arm in ("gpt", "nextlat"):
            model, fabric, settings, _ = load_checkpoint(
                args.root / f"seed-{seed}" / arm, manifest, eval_hash, commit)
            before = original[seed, arm]
            if (settings["seed"], settings["algorithm"], settings["steps"]) != (seed, arm, before["step"]):
                raise ValueError("The checkpoint differs from the original matched evaluation.")
            core = model.model.module
            logits, _ = prefix_outputs(core, fabric, rows, eos, 64)
            margins, detail, accuracy = matched_parts(
                logits, torch.tensor(candidate_ids, device=fabric.device), decisions, graph, turn_tokens)
            if abs(accuracy - before["continuations_by_shared_turns"][str(length - 1)]["final_turn_accuracy"]) > 0.005:
                raise ValueError("The original native score was not reproduced.")
            ordinary_logits, _ = prefix_outputs(core, fabric, ordinary, eos, 64)
            run_info = {"seed": seed, "arm": arm, "step": settings["steps"], "device": str(fabric.device),
                        "native_accuracy": accuracy}
            row = {**run_info, "margins": margins, "selected_log_terms": detail,
                   "ordinary": ordinary_metrics(ordinary_logits, targets, nodes, graph, turn_tokens)}
            write_json(args.out / f"seed-{seed}-{arm}.json", row)
            results.append(row)
            print("DECOMPOSITION_RESULT", json.dumps(run_info), flush=True)
            del core, fabric, model
    write_json(args.out / "summary.json", {**details, "comparisons": summary(results, choices)})
    print("DECOMPOSITION_COMPLETE", args.out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "prior", "graph-results", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Use unique seeds.")
    run(args)


if __name__ == "__main__":
    main()
