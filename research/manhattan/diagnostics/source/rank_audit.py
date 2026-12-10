"""Audit layerwise spectral effective rank using the same packed inputs as the study."""
from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from manhattan.compression import rank_blocks
from manhattan.data import graph_data, write_json
from manhattan.diagnostics import load_checkpoint, verify_upstream

CONFIG = json.loads(Path(__file__).with_name("diagnostic_protocol.json").read_text())


def capture(name, matrices, start):
    def hook(_module, _inputs, value):
        out = value.flatten(0, 1)
        matrices[name][start:start + len(out)] = out.float().cpu().numpy()
    return hook


@torch.inference_mode()
def audit(root, seed, arm, threads, out, rank_count):
    manifest = json.loads((root / "data/manifest.json").read_text())
    digest = hashlib.sha256((root / "data/evaluation.json").read_bytes()).hexdigest()
    commit = verify_upstream()
    train = root / f"seed-{seed}" / arm
    model, fabric, settings, _ = load_checkpoint(train, manifest, digest, commit, device="cpu")
    torch.set_num_threads(threads)
    if settings["algorithm"] != arm or settings["seed"] != seed:
        raise ValueError("Wrong checkpoint identity.")
    if rank_count == CONFIG["rank_blocks"] and (
        settings["steps"] != CONFIG["steps"] or manifest["block_size"] != CONFIG["rank_block_length"]
    ):
        raise ValueError("Wrong checkpoint milestone or block length.")
    _, graph = graph_data(root / "cache")
    blocks, route_count = rank_blocks(root / "cache", manifest, graph, rank_count)
    core = model.model.module
    modules = {"embedding": core.token_embedding,
               **{f"layer_{i:02d}": block for i, block in enumerate(core.transformer.blocks, 1)},
               "final_norm": core.transformer.norm}
    total, width = blocks.size, settings["width"]
    mats = {name: np.empty((total, width), dtype=np.float32) for name in modules}
    for index in range(0, len(blocks), 8):
        batch = torch.from_numpy(blocks[index:index + 8].astype(np.int64))
        start = index * blocks.shape[1]
        with ExitStack() as hooks:
            for name, module in modules.items():
                handle = module.register_forward_hook(capture(name, mats, start))
                hooks.callback(handle.remove)
            first, second = core(batch, return_hidden_states=True)
        end = start + batch.numel()
        if not np.array_equal(second.flatten(0, 1).numpy(), mats["final_norm"][start:end]):
            raise ValueError("Post-norm activations do not match the final hidden-state return.")
        if arm == "nextlat" and not np.array_equal(
            first.flatten(0, 1).numpy(), mats["embedding"][start:end]
        ):
            raise ValueError("The released NextLat extraction does not match token embeddings.")
    stages = {}
    floor = CONFIG["rank_singular_value_cutoff"]
    for name, values in mats.items():
        spectrum = torch.linalg.svdvals(torch.from_numpy(values)).double()
        keep = spectrum[spectrum >= floor]
        weights = keep / keep.sum()
        rank = float(torch.exp(-torch.sum(weights * weights.log())))
        release_weights = (spectrum / spectrum.sum()).clamp(min=floor)
        release_rank = float(torch.exp(-torch.sum(release_weights * release_weights.log())))
        stages[name] = {"effective_rank": rank, "clamp_after_normalizing_rank": release_rank,
                        "singular_values": spectrum.tolist()}
        print(f"RANK_AUDIT {seed} {arm} {name} {rank:.6f}", flush=True)
    original_extraction = "embedding" if arm == "nextlat" else "final_norm"
    with (train / f"step-{settings['steps']:07d}.pt").open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"seed": seed, "arm": arm, "steps": settings["steps"],
              "device": str(fabric.device), "dtype": "float32", "torch": str(torch.__version__),
              "upstream_commit": commit, "checkpoint_sha256": checkpoint_sha,
              "evaluation_sha256": digest, "rank_input_shape": list(blocks.shape),
              "rank_input_sha256": hashlib.sha256(blocks.tobytes()).hexdigest(),
              "rank_heldout_routes_read": route_count, "controlled_release_extraction": original_extraction,
              "correct_extraction": "final_norm", "layers": stages}
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"rank-{seed}-{arm}.json"
    tmp = dest.with_suffix(".tmp")
    write_json(tmp, result)
    tmp.replace(dest)
    print("RANK_AUDIT_COMPLETE", dest, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=CONFIG["seeds"], required=True)
    parser.add_argument("--arm", choices=CONFIG["conditions"], required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rank-count", type=int, default=CONFIG["rank_blocks"])
    opts = parser.parse_args()
    audit(opts.root, opts.seed, opts.arm, opts.threads, opts.out, opts.rank_count)
