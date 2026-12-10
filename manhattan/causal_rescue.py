"""Test whether a frozen-state legality edit selectively rescues wrong turn rankings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from manhattan.compression import LENGTHS, matched_cases
from manhattan.data import graph_data, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream
from manhattan.information_data import collect_prefixes, continuation_pairs
from manhattan.readout_interventions import as_accuracy, fit_directions, pair_margins, prefix_outputs
from manhattan.route_preference import annotate, interval
from manhattan.turn_probe import examples, input_digest


ARMS = ("gpt", "nextlat")
DAMAGE_CAP = 2.0


def fresh_cases(cache, manifest, evaluation, graph, original, fitting, count):
    excluded = {case[side][0] for case in [*original, *fitting] for side in ("left", "right")}
    prefixes = collect_prefixes(cache, manifest, evaluation, graph)
    pairs = continuation_pairs([row for row in prefixes if row[0][0] not in excluded], graph, count)
    cases, common = matched_cases(pairs, graph, manifest["eos"])
    if len(pairs) != count or len(common) != count:
        raise ValueError("Insufficient fresh route pairs with independent starting points.")
    return cases[max(LENGTHS)], len({pair[side][0] for pair in pairs for side in ("left", "right")})


def prepare_rows(cases, graph, eos, turns):
    labels = annotate(cases, graph, eos)
    rows, candidates = examples(cases)
    if candidates != [d["turn"] for d in labels]:
        raise ValueError("Graph label order differs from the checkpoint inputs.")
    mask = [[turn not in graph[item["states"][1]] for turn in turns] for item in labels]
    return rows, candidates, mask


def outcome(logits, candidates, turns, illegal_mask):
    on_illegal = logits[1::2]
    probs_given_turn = on_illegal[:, turns].softmax(1)
    chosen = on_illegal.gather(1, candidates[:, None]).squeeze(1)
    return {
        "margin": pair_margins(logits, candidates).tolist(),
        "illegal_mass_pp": ((probs_given_turn * illegal_mask).sum(1).reshape(-1, 2) * 100).tolist(),
        "candidate_probability_pp": (
            (chosen - on_illegal.logsumexp(1)).exp().reshape(-1, 2) * 100
        ).tolist(),
    }


def readout_edits(core, fabric, fit, query, layer, eos, controls):
    fit_rows, fit_turns = fit
    fit_turns = torch.tensor(fit_turns, device=fabric.device)
    _, states = prefix_outputs(core, fabric, fit_rows, eos, 64, layer=layer)
    supported, query_index = query.unique(sorted=True, return_inverse=True)
    directions = fit_directions(states, fit_turns, supported)
    per_turn = []
    for turn, vector in zip(supported, directions, strict=True):
        projections = states[fit_turns.repeat_interleave(2) == turn] @ vector
        per_turn.append(projections.std(unbiased=False))
    scale = torch.stack(per_turn)
    if not (torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("Fit projections need positive finite standard deviations.")

    rng = torch.Generator().manual_seed(683)
    random = torch.randn(controls, len(directions), directions.size(1), generator=rng).to(fabric.device)
    random -= (random * directions).sum(-1, keepdim=True) * directions
    vectors = torch.cat((directions[None], F.normalize(random, dim=-1)), dim=0)
    bounds = vectors.norm(dim=-1)
    torch.testing.assert_close(bounds, torch.ones_like(bounds))
    # One negative shift for the illegal side, with exactly the same norm for each control.
    return -vectors[:, query_index] * scale[query_index][None, :, None]


@torch.no_grad()
def sweep(core, fabric, fit, data, eos, turns, strengths, random_controls):
    rows, candidate_ids, mask = data
    candidates = torch.tensor(candidate_ids, device=fabric.device)
    illegal_mask = torch.tensor(mask, device=fabric.device)
    baseline_logits, _ = prefix_outputs(core, fabric, rows, eos, 64)
    baseline = outcome(baseline_logits, candidates, turns, illegal_mask)
    result = {"baseline": baseline, "patches": {}}
    if not strengths:
        return result
    blocks = core.transformer.blocks
    layer = blocks[max(1, len(blocks) // 2) - 1]
    edits = readout_edits(core, fabric, fit, candidates, layer, eos, random_controls)
    deltas = torch.zeros((len(rows), edits.size(-1)), device=fabric.device)
    for strength in strengths:
        patched = []
        for values in edits:
            deltas[1::2] = strength * values
            logits, _ = prefix_outputs(core, fabric, rows, eos, 64, layer=layer, deltas=deltas)
            patched.append(outcome(logits, candidates, turns, illegal_mask))
        result["patches"][str(strength)] = {"target": patched[0], "random": patched[1:]}
    return result


def split_models(args, name, data, fit, turns, strengths_by_arm, manifest, eval_hash, commit, original):
    data_out = args.out / name
    data_out.mkdir(parents=True, exist_ok=True)
    output = {}
    for seed in args.seeds:
        for arm in ARMS:
            model, fabric, settings, _ = load_checkpoint(
                args.root / f"seed-{seed}" / arm, manifest, eval_hash, commit)
            old = original[seed, arm]
            if (settings["seed"], settings["algorithm"], settings["steps"]) != (seed, arm, old["step"]):
                raise ValueError("The original saved checkpoint is required.")
            row = sweep(model.model.module, fabric, fit, data, manifest["eos"], turns,
                        strengths_by_arm[arm], args.random_controls)
            baseline = as_accuracy(torch.tensor(row["baseline"]["margin"], dtype=torch.float64))
            expected = old["continuations_by_shared_turns"][str(max(LENGTHS) - 1)]["final_turn_accuracy"]
            if name == "calibration" and abs(baseline - expected) > 0.005:
                raise ValueError("Original unedited ranking accuracy was not reproduced.")
            write_json(data_out / f"seed-{seed}-{arm}.json", row)
            output[seed, arm] = row
            print("CAUSAL_RESCUE_MODEL", json.dumps({
                "split": name, "seed": seed, "arm": arm, "step": settings["steps"],
                "device": str(fabric.device), "baseline_accuracy": baseline,
            }), flush=True)
            del model, fabric
    return output


def compare_strength(data, seeds, arm, strength, masks, bootstrap=None):
    whole = [data[seed, arm] for seed in seeds]
    baseline = {key: np.asarray([item["baseline"][key] for item in whole])
                for key in whole[0]["baseline"]}
    if strength:
        patches = [item["patches"][str(strength)] for item in whole]
        target = {key: np.asarray([item["target"][key] for item in patches]) for key in baseline}
        random = {key: np.asarray([[draw[key] for draw in item["random"]] for item in patches])
                  for key in baseline}
    else:
        target = baseline
        random = {key: value[:, None] for key, value in baseline.items()}

    def masked(target_value, random_value, mask):
        counts = mask.sum(2)
        denom = counts.sum()
        if denom == 0:
            return {"events": 0, "target": None, "random": None, "target_minus_random": None}
        target_totals = (target_value * mask).sum(2)
        random_totals = (random_value * mask).sum(2)
        delta = target_totals - random_totals
        contrast = {"estimate": float(delta.sum() / denom)}
        if bootstrap is not None:
            pairs = bootstrap
            with np.errstate(divide="ignore", invalid="ignore"):
                sampled = delta.sum(0)[pairs].sum(1) / counts.sum(0)[pairs].sum(1)
            contrast.update(interval(delta.sum() / denom, sampled))
        return {
            "events": int(denom), "target": float(target_totals.sum() / denom),
            "random": float(random_totals.sum() / denom), "target_minus_random": contrast,
            "target_by_seed": [float(t.sum() / c.sum()) if c.sum() else None
                                for t, c in zip(target_totals, counts, strict=True)],
            "random_by_seed": [float(t.sum() / c.sum()) if c.sum() else None
                                for t, c in zip(random_totals, counts, strict=True)],
        }

    target_valid = (target["margin"] > 0) * 100
    random_valid = (random["margin"] > 0).mean(1) * 100
    return {
        "rescue_pp": masked(target_valid, random_valid, masks["rescue"]),
        "damage_pp": masked(100 - target_valid, 100 - random_valid, masks["damage"]),
        "illegal_mass_change_on_failures_pp": masked(
            target["illegal_mass_pp"] - baseline["illegal_mass_pp"],
            random["illegal_mass_pp"].mean(1) - baseline["illegal_mass_pp"], masks["rescue"]),
        "candidate_probability_change_on_failures_pp": masked(
            target["candidate_probability_pp"] - baseline["candidate_probability_pp"],
            random["candidate_probability_pp"].mean(1) - baseline["candidate_probability_pp"], masks["rescue"]),
    }


def outcome_masks(data, seeds):
    correct = {arm: np.asarray([data[s, arm]["baseline"]["margin"] for s in seeds]) > 0 for arm in ARMS}
    return {arm: {"rescue": correct[other] & ~correct[arm], "damage": correct[arm]}
            for arm, other in (("gpt", "nextlat"), ("nextlat", "gpt"))}


def select_strength(calibration, strengths):
    scores = []
    for strength in strengths:
        summary = calibration[str(strength)]
        rescue = summary["rescue_pp"]["target_minus_random"]
        damage = summary["damage_pp"]["target"]
        if rescue is not None and damage is not None and damage <= DAMAGE_CAP and rescue["estimate"] > 0:
            scores.append((rescue["estimate"], -damage, -strength))
    return -max(scores)[2] if scores else 0.0


def run(args):
    manifest = json.loads((args.data / "manifest.json").read_text())
    eval_bytes = (args.data / "evaluation.json").read_bytes()
    eval_hash = hashlib.sha256(eval_bytes).hexdigest()
    prior = json.loads((args.prior / "summary.json").read_text())
    original = json.loads((args.prior / "inputs.json").read_text())
    probe_summary = json.loads((args.probe / "summary.json").read_text())
    fit = json.loads((args.probe / "fit_cases.json").read_text())
    if not (eval_hash == prior["original_evaluation_sha256"]
            and input_digest(original) == prior["inputs_sha256"] == probe_summary["test_inputs_sha256"]
            and input_digest(fit) == probe_summary["fit_cases_sha256"]):
        raise ValueError("Existing inputs and direction fit cases must match the saved runs.")
    _, graph = graph_data(args.cache)
    turns = sorted({turn for neighbors in graph.values() for turn in neighbors})
    eos = manifest["eos"]
    length = str(max(LENGTHS))
    old_cases, fit_cases = original["cases"][length], fit[length]
    fresh, origins = fresh_cases(args.cache, manifest, json.loads(eval_bytes), graph,
                                original["pairs"], fit_cases, args.fresh_pairs)
    inputs = {
        "calibration_pairs": len(old_cases), "direction_fit_pairs": len(fit_cases),
        "fresh_pairs": len(fresh), "fresh_origins": origins, "fresh_sha256": input_digest(fresh),
        "fit_sha256": probe_summary["fit_cases_sha256"], "calibration_sha256": prior["inputs_sha256"],
        "random_controls": args.random_controls, "strengths_in_fit_standard_deviations": args.strengths,
        "calibration_damage_cap_pp": DAMAGE_CAP, "seed_order": args.seeds,
        "shared_turns": max(LENGTHS) - 1,
    }
    print("CAUSAL_RESCUE_INPUTS", json.dumps(inputs), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "fresh_cases.json", fresh)
    commit = verify_upstream()
    checkpoints = {(row["seed"], row["arm"]): row for row in prior["results"]}
    fit_data = examples(fit_cases)
    calibrated = split_models(
        args, "calibration", prepare_rows(old_cases, graph, eos, turns), fit_data, turns,
        {"gpt": (), "nextlat": args.strengths}, manifest, eval_hash, commit, checkpoints)
    calib_masks = outcome_masks(calibrated, args.seeds)
    calib_summary = {
        str(s): compare_strength(calibrated, args.seeds, "nextlat", s, calib_masks["nextlat"])
        for s in args.strengths}
    chosen = select_strength(calib_summary, args.strengths)
    write_json(args.out / "calibration.json", {"selected_strength": chosen, "sweep": calib_summary})
    print("CAUSAL_RESCUE_STRENGTH_LOCKED", chosen, flush=True)

    evaluated = split_models(
        args, "fresh", prepare_rows(fresh, graph, eos, turns), fit_data, turns,
        {arm: args.strengths for arm in ARMS}, manifest, eval_hash, commit, checkpoints)
    masks = outcome_masks(evaluated, args.seeds)
    draws = np.random.default_rng(644).integers(len(fresh), size=(10_000, len(fresh)))
    comparisons = {
        arm: {str(s): compare_strength(evaluated, args.seeds, arm, s, masks[arm], draws)
              for s in [0.0, *args.strengths]}
        for arm in ARMS}
    primary_failures = masks["nextlat"]["rescue"]
    ntp_same_cases = compare_strength(
        evaluated, args.seeds, "gpt", chosen,
        {"rescue": primary_failures, "damage": primary_failures}, draws)
    ntp_same_cases.pop("rescue_pp")
    write_json(args.out / "summary.json", {
        **inputs, "locked_strength": chosen, "calibration": calib_summary,
        "fresh_sweep": comparisons, "fresh_primary": {arm: comparisons[arm][str(chosen)] for arm in ARMS},
        "ntp_control_on_nextlat_failures": ntp_same_cases,
        "fresh_baseline_accuracy": {
            arm: [as_accuracy(torch.tensor(evaluated[s, arm]["baseline"]["margin"], dtype=torch.float64))
                  for s in args.seeds] for arm in ARMS},
    })
    print("CAUSAL_RESCUE_COMPLETE", args.out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "cache", "prior", "probe", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fresh-pairs", type=int, default=384)
    parser.add_argument("--random-controls", type=int, default=4)
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0])
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if (min(args.fresh_pairs, args.random_controls) < 1 or len(set(args.seeds)) != len(args.seeds)
            or not all(np.isfinite(s) and s > 0 for s in args.strengths)
            or len(set(args.strengths)) != len(args.strengths)):
        parser.error("Use positive budgets, positive distinct strengths and unique seeds.")
    run(args)


if __name__ == "__main__":
    main()
