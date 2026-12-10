"""Score route prefixes and intervene on a fitted turn-legality direction."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def prefix_outputs(core, fabric, rows, eos, batch_size, layer=None, deltas=None):
    """Collect final-position logits and optionally observe or modify a single layer."""
    logits, features = [], []
    for start in range(0, len(rows), batch_size):
        prefixes = [prefix for prefix, _ in rows[start:start + batch_size]]
        width = max(map(len, prefixes))
        tokens = torch.tensor([list(p) + [eos] * (width - len(p)) for p in prefixes],
                              device=fabric.device)
        row = torch.arange(len(prefixes), device=fabric.device)
        position = torch.tensor([len(p) - 1 for p in prefixes], device=fabric.device)

        def hook(_module, _inputs, output):
            selected = output[row, position]
            if deltas is None:
                features.append(selected.float())
                return None
            updated = output.clone()
            updated[row, position] = (selected.float() + deltas[start:start + len(row)]).to(output.dtype)
            return updated

        handle = layer.register_forward_hook(hook) if layer is not None else None
        try:
            with fabric.autocast():
                output = core(tokens)
            logits.append(output[row, position].float())
        finally:
            if handle is not None:
                handle.remove()
    return torch.cat(logits), torch.cat(features) if features else None


def pair_margins(logits, candidates, turn_tokens=None):
    """Score the same candidate in its legal and illegal history."""
    target = logits.gather(1, candidates.repeat_interleave(2)[:, None]).squeeze(1)
    choices = logits if turn_tokens is None else logits.index_select(1, turn_tokens)
    scores = (target - choices.logsumexp(1)).reshape(-1, 2)
    return (scores[:, 0] - scores[:, 1]).reshape(-1, 2)


def as_accuracy(margins):
    return float(((margins > 0).double() + 0.5 * (margins == 0)).mean())


def fit_directions(states, candidates, test_candidates):
    """Fit separate balanced ridge readouts, then express them in activation coordinates."""
    states = states.double()
    scale = states.std(0, unbiased=False).clamp_min(1e-8)
    readouts = torch.empty((len(test_candidates), states.size(1)), device=states.device)
    labels = torch.tensor([1.0, -1.0], dtype=states.dtype, device=states.device)
    for turn in test_candidates.unique().tolist():
        fit = states[candidates.repeat_interleave(2) == turn] / scale
        if len(fit) < 2:
            raise ValueError(f"No fit pairs for test turn {turn}.")
        fit = fit - fit.mean(0)
        covariance = fit.T @ fit / len(fit)
        covariance.diagonal().add_(0.01)
        weight = torch.linalg.solve(covariance, fit.T @ labels.repeat(len(fit) // 2) / len(fit))
        readouts[test_candidates == turn] = (weight / scale).float()
    if (readouts.norm(dim=1) == 0).any():
        raise ValueError("A probe direction has zero norm.")
    return F.normalize(readouts)


@torch.no_grad()
def swap_direction(core, fabric, fit, test, eos, batch_size, random_controls):
    """Swap each pair's projections at the middle layer and match random patch norms."""
    blocks = core.transformer.blocks
    layer_number = max(1, len(blocks) // 2)
    layer = blocks[layer_number - 1]
    fit_rows, fit_turns = fit
    test_rows, test_turns = test
    _, train = prefix_outputs(core, fabric, fit_rows, eos, batch_size, layer=layer)
    baseline, states = prefix_outputs(core, fabric, test_rows, eos, batch_size, layer=layer)
    directions = fit_directions(train, fit_turns, test_turns)
    paired_states = states.reshape(-1, 2, states.size(1))
    projection_gap = ((paired_states[:, 0] - paired_states[:, 1]) * directions).sum(1)
    widths = torch.stack((-projection_gap, projection_gap), 1)

    def patch(vector):
        deltas = (widths[:, :, None] * vector[:, None, :]).flatten(0, 1)
        output, _ = prefix_outputs(core, fabric, test_rows, eos, batch_size, layer=layer, deltas=deltas)
        return pair_margins(output, test_turns)

    baseline_margins = pair_margins(baseline, test_turns)
    changed = patch(directions)
    rng = torch.Generator().manual_seed(867)
    controls = []
    for _ in range(random_controls):
        # Use one random direction per turn and orthogonalize to the fitted direction.
        random_by_turn = torch.randn(int(test_turns.max()) + 1, states.size(1), generator=rng)
        vector = random_by_turn.to(states.device)[test_turns]
        orthogonal = vector - (vector * directions).sum(1, keepdim=True) * directions
        controls.append(patch(F.normalize(orthogonal)))
    random_margins = torch.stack(controls)
    target_drop = (baseline_margins - changed).mean(1)
    control_drop = (baseline_margins - random_margins.mean(0)).mean(1)
    return {
        "layer_after_block": layer_number,
        "middle_probe_accuracy": as_accuracy(projection_gap.reshape(-1, 2)),
        "target_swap_accuracy": as_accuracy(changed),
        "random_swap_accuracy": sum(as_accuracy(x) for x in random_margins) / random_controls,
        "target_margin_drop_nats": float(target_drop.mean()),
        "random_margin_drop_nats": float(control_drop.mean()),
    }, (target_drop - control_drop).tolist()
