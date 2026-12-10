"""Train a matched NTP or NextLat arm on fixed, pretokenized Manhattan routes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import lightning as L
import numpy as np
import torch
from torch.nn import functional as F

from run_pathstar import GPT, GPTConfig, NextLat, NextLatConfig, backward_batch, verify_upstream
from manhattan.data import graph_data, write_json
from models.model_mtp_gloeckle import MTPGloeckle, MTPGloeckleConfig


def build(args, manifest, fabric):
    config = dict(n_layer=args.layers, n_embd=args.width, n_head=args.heads,
                  block_size=manifest["block_size"], vocab_size=manifest["vocab_size"],
                  eos_token_id=manifest["eos"], context_length=0)
    torch.manual_seed(args.seed)
    base = GPT(GPTConfig(**config))
    if args.algorithm == "nextlat":
        torch.manual_seed(args.seed + 1)
        model = NextLat(NextLatConfig(**config, mtp_horizon=args.horizon,
                                      lambda_mse=getattr(args, "lambda_mse", 1.0),
                                      lambda_kl=getattr(args, "lambda_kl", 0.1), proj_factor=2.0))
        missing, unexpected = model.model.load_state_dict(base.model.state_dict(), strict=False)
        assert missing and all(key.startswith("dynamics_model.") for key in missing) and not unexpected
    elif args.algorithm == "mtp":
        torch.manual_seed(args.seed + 1)
        model = MTPGloeckle(MTPGloeckleConfig(**config, mtp_horizon=args.horizon))
        # The pinned MTP wrapper omits EOS when it creates its inner configuration.
        model.model.config.eos_token_id = manifest["eos"]
        trunk = model.model.shared_trunk.blocks
        trunk.load_state_dict(base.model.transformer.blocks[:-1].state_dict())
        head = model.model.mtp_heads[0]
        head.block.load_state_dict(base.model.transformer.blocks[-1].state_dict())
        head.norm.load_state_dict(base.model.transformer.norm.state_dict())
        model.model.token_embedding.load_state_dict(base.model.token_embedding.state_dict())
        model.model.lm_head.load_state_dict(base.model.lm_head.state_dict())
    else:
        model = base
    model.configure_optimizers(0.01, 1e-4, (0.9, 0.95), use_fused=False)
    model.setup_fabric(fabric)
    return model


def prediction_states(core, sequences):
    if not hasattr(core, "mtp_heads"):
        return core(sequences, return_hidden_states=True)[1]
    states = []

    def capture(_module, _inputs, output):
        states.append(output)

    handle = core.mtp_heads[0].norm.register_forward_hook(capture)
    try:
        core(sequences)
        return states[0]
    finally:
        handle.remove()


def decode(core, sequences, fabric):
    with fabric.autocast():
        states = prediction_states(core, sequences)
        logits = core.lm_head(states[:, -1])
    return states[:, -1].float(), logits.float().log_softmax(-1)


def score_suffix(core, prefix, suffix, fabric):
    route = torch.tensor([prefix + suffix[:-1]], device=fabric.device)
    with fabric.autocast():
        logits = core(route)[0, -len(suffix):].float()
    targets = torch.tensor(suffix, device=fabric.device)
    return float(logits.log_softmax(-1).gather(1, targets[:, None]).sum())


def sampled_precision(core, pairs, eos, fabric, repetitions, generator, details=None):
    # Table 1's directional acceptance test, using a fixed set of held-back route pairs.
    # Apply its 0.01 per-token threshold up to EOS or the 100-token route limit.
    successes = []
    for index, pair in enumerate(pairs):
        left = torch.tensor([pair["left"]], device=fabric.device)
        right = torch.tensor([pair["right"]], device=fabric.device)
        prefix_length = left.size(1)
        left = left.repeat(repetitions, 1)
        stopped = torch.zeros(repetitions, dtype=torch.bool, device=fabric.device)
        while left.size(1) < 100 and not bool(stopped.all()):
            _, log_probs = decode(core, left, fabric)
            token = torch.multinomial(log_probs.exp(), 1, generator=generator)
            token[stopped] = eos
            left = torch.cat((left, token), dim=1)
            stopped |= token[:, 0] == eos
        suffix = left[:, prefix_length:]
        alternate = torch.cat((right.repeat(repetitions, 1), suffix[:, :-1]), dim=1)
        with fabric.autocast():
            logits = core(alternate)[:, -suffix.size(1):].float()
        log_probs = logits.log_softmax(-1).gather(-1, suffix[..., None]).squeeze(-1)
        after_eos = (suffix == eos).cumsum(-1) - (suffix == eos).long() > 0
        passed = (log_probs > np.log(0.01)) | after_eos
        successes.append(bool(passed.all()))
        if details is not None:
            samples = []
            for tokens, passes, scores in zip(
                suffix.tolist(), passed.tolist(), log_probs.tolist()
            ):
                ended = eos in tokens
                length = tokens.index(eos) + 1 if ended else len(tokens)
                first_failure = next((i for i in range(length) if not passes[i]), None)
                samples.append({
                    "tokens": tokens[:length],
                    "ended": ended,
                    "first_below_threshold": first_failure,
                    "min_alternate_probability": float(np.exp(min(scores[:length]))),
                })
            details[index]["samples"] = samples
    return sum(successes) / len(successes)


@torch.inference_mode()
def evaluate(model, evaluation, graph, eos, fabric, repetitions, details=None):
    model.eval()
    core = model.model.module
    correct = count = 0
    # The same legality test as upstream next_token_test, vectorizing the model pass only.
    for start in range(0, len(evaluation["routes"]), 16):
        routes = evaluation["routes"][start:start + 16]
        width = max(map(len, routes))
        inputs = torch.tensor([route + [eos] * (width - len(route)) for route in routes],
                              device=fabric.device)
        with fabric.autocast():
            top = core(inputs).argmax(-1).cpu().tolist()
        for route, predictions in zip(routes, top):
            node, goal = route[:2]
            for turn, pred in zip(route[2:], predictions[1:]):
                correct += pred in graph[node] or (pred == eos and node == goal)
                count += 1
                if turn != eos:
                    node = graph[node][turn]

    result = {"legal_turn_accuracy": correct / count, "legal_turn_targets": count}
    for kind in ("same", "different"):
        distances, js_values, ordering = [], [], []
        for index, pair in enumerate(evaluation[kind]):
            prefixes = torch.tensor([pair["left"], pair["right"]], device=fabric.device)
            states, logs = decode(core, prefixes, fabric)
            distances.append(float(1 - F.cosine_similarity(states[0], states[1], dim=0)))
            mixture = torch.logsumexp(logs, dim=0) - np.log(2)
            js_values.append(float((logs.exp() * (logs - mixture)).sum(-1).mean()))
            margins = []
            if kind == "different":
                for left, right in (("left", "right"), ("right", "left")):
                    suffix = pair[left + "_suffix"]
                    margin = score_suffix(core, pair[left], suffix, fabric) - score_suffix(
                        core, pair[right], suffix, fabric)
                    margins.append(margin)
                    ordering.append(1.0 if margin > 0 else 0.5 if margin == 0 else 0.0)
            if details is not None:
                details[kind].append({
                    "pair": index,
                    "cosine_distance": distances[-1],
                    "next_token_js": js_values[-1],
                    "suffix_log_probability_margins": margins,
                })
        result[kind + "_cosine_distance"] = float(np.mean(distances))
        result[kind + "_next_token_js"] = float(np.mean(js_values))
        if ordering:
            result["distinguishing_suffix_accuracy"] = float(np.mean(ordering))
            result["distinguishing_suffix_count"] = len(ordering)
    if repetitions:
        generator = torch.Generator(device=fabric.device).manual_seed(9182)
        result["sequence_compression_precision"] = sampled_precision(
            core, evaluation["same"], eos, fabric, repetitions, generator,
            details["same"] if details is not None else None)
        result["suffix_samples_per_pair"] = repetitions
    return result


def save_checkpoint(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithm", choices=("gpt", "nextlat", "mtp"), required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--lambda-mse", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--lambda-kl", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--suffix-samples", type=int, default=30)
    args = parser.parse_args(argv)
    if args.batch < 1 or args.microbatch < 1 or args.batch % args.microbatch:
        parser.error("Microbatch size must be a positive divisor of batch size.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("Use a positive step budget.")
    if args.suffix_samples < 0:
        parser.error("Suffix sample count cannot be negative.")
    overrides = [getattr(args, key) for key in ("lambda_mse", "lambda_kl") if hasattr(args, key)]
    if overrides and (args.algorithm != "nextlat" or any(not math.isfinite(x) or x < 0 for x in overrides)):
        parser.error("Auxiliary weights are finite nonnegative options for NextLat.")
    cuda = args.device == "cuda"
    if cuda and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("The CUDA experiment requires an allocated GPU with BF16 support.")

    torch.set_num_threads(2)
    commit = verify_upstream()
    manifest = json.loads((args.data / "manifest.json").read_text())
    packed = np.load(args.data / "train.npy", mmap_mode="r")
    assert packed.shape == (manifest["blocks"], manifest["block_size"])
    evaluation_path = args.data / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text())
    _, graph = graph_data(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    steps = args.max_steps or len(packed) // args.batch
    if steps < 1 or steps > len(packed) // args.batch:
        raise ValueError("Step budget must fit within one shuffled pass through the packed data.")
    milestones = sorted({max(1, round(0.1 * steps)), max(1, round(0.5 * steps)), steps})
    settings = {key: value for key, value in vars(args).items() if key not in ("out", "data", "cache")}
    settings.update({"steps": steps, "evaluation_sha256": hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),
                     "data": manifest, "upstream_commit": commit})
    metadata_path = args.out / "settings.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != settings:
        raise ValueError("Output directory belongs to a different run.")
    write_json(metadata_path, settings)

    fabric = L.Fabric(accelerator=args.device, devices=1, precision="bf16-mixed" if cuda else "32-true")
    fabric.launch()
    model = build(args, manifest, fabric)
    order = torch.randperm(len(packed), generator=torch.Generator().manual_seed(args.seed + 9000)).numpy()
    checkpoints = sorted(args.out.glob("step-*.pt"))
    results = {}
    saved_step, train_seconds, peak_bytes = 0, 0.0, 0
    if checkpoints:
        saved = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        model.model.module.load_state_dict(saved["model"])
        model.optimizer.load_state_dict(saved["optimizer"])
        saved_step, train_seconds, peak_bytes = saved["step"], saved["seconds"], saved["peak_bytes"]

    print(f"MANHATTAN_RUN algorithm={args.algorithm} seed={args.seed} steps={steps} "
          f"device={torch.cuda.get_device_name() if cuda else 'cpu'} resume_step={saved_step}", flush=True)
    for stage in milestones:
        result_path = args.out / f"metrics-{stage:07d}.json"
        if result_path.exists():
            results[str(stage)] = json.loads(result_path.read_text())
            continue
        if stage < saved_step:
            raise RuntimeError(f"Missing metrics for previously completed step {stage}.")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for step in range(saved_step + 1, stage + 1):
            positions = order[(step - 1) * args.batch:step * args.batch]
            batch = torch.from_numpy(packed[positions].astype(np.int64)).to(fabric.device)
            model.train()
            model.optimizer.zero_grad(set_to_none=True)
            losses = backward_batch(model, batch, args.microbatch)
            model.optimizer_step(grad_clip=1.0)
            if step == 1 or step % 100 == 0:
                print(f"step={step} ntp={float(losses['next_token_loss']):.4f}", flush=True)
        if cuda:
            torch.cuda.synchronize()
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated())
        if stage > saved_step:
            train_seconds += time.monotonic() - started
            save_checkpoint(args.out / f"step-{stage:07d}.pt", {
                "model": model.model.module.state_dict(), "optimizer": model.optimizer.state_dict(),
                "step": stage, "seconds": train_seconds, "peak_bytes": peak_bytes})
        saved_step = stage
        metrics = evaluate(model, evaluation, graph, manifest["eos"], fabric, args.suffix_samples)
        tokens = stage * args.batch * manifest["block_size"]
        metrics.update({"step": stage, "training_tokens": tokens, "train_seconds": train_seconds,
                        "train_tokens_per_second": tokens / train_seconds,
                        "peak_training_gpu_bytes": peak_bytes if cuda else None,
                        "training_a100_hours": train_seconds / 3600 if cuda and
                        "A100" in torch.cuda.get_device_name() else None})
        write_json(result_path, metrics)
        results[str(stage)] = metrics
        print("MANHATTAN_CHECKPOINT", json.dumps(metrics), flush=True)
    write_json(args.out / "results.json", {"status": "completed", **settings, "checkpoints": results})
    print("MANHATTAN_RUN_COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
