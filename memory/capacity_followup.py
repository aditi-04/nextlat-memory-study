"""Matched small-model pilots for cue load, hard memory capacity, and Bayesian beliefs."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from run_pathstar import GPT, GPTConfig, NextLatConfig, verify_upstream
from models.model_nextlat import NextLatDynamicsModel


CUE_COUNT = 8
QUERY = 3
NOISE = QUERY + CUE_COUNT
VOCAB = NOISE + 8
TRAIN_DELAYS = (8, 16)
EVAL_DELAYS = (*TRAIN_DELAYS, 32, 64)
HORIZON = 3
TRANSITION = torch.tensor([[0.85, 0.12, 0.03], [0.05, 0.80, 0.15], [0.10, 0.08, 0.82]])
EMIT_ONE = torch.tensor([0.08, 0.53, 0.88])


class SequenceModel(nn.Module):
    def __init__(self, objective, vocab, width, bits, recall):
        super().__init__()
        cfg = dict(block_size=100, vocab_size=vocab, n_layer=2, n_head=4, n_embd=width,
                   eos_token_id=-1, dropout=0.0)
        self.core = GPT(GPTConfig(**cfg)).model
        self.bits = bits
        self.objective = objective
        if recall:
            self.query = nn.Embedding(CUE_COUNT, width)
            self.answer_head = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 2))
        if bits:
            self.compress = nn.Linear(width, bits)
            self.expand = nn.Linear(bits, width)
        if objective == "nextlat":
            self.dynamics = NextLatDynamicsModel(NextLatConfig(**cfg, proj_factor=1.0))
        elif objective == "mtp":
            self.offset_heads = nn.ModuleList(nn.Linear(width, width) for _ in range(HORIZON))

    def answer(self, states, query):
        value = states[:, -1]
        if self.bits:
            # The query arrives after the summary. The readout can see exactly
            # these binary values and the query identity, with no history bypass.
            soft = self.compress(states[:, -2]).tanh()
            hard = torch.where(soft >= 0, 1.0, -1.0)
            # Compute the zero-valued term first so the forward code is exactly binary.
            code = hard + (soft - soft.detach())
            value = self.expand(code)
        return self.answer_head(torch.cat((value, self.query(query)), dim=1))

    def aux_loss(self, tokens, logits, states):
        if self.objective == "gpt":
            return states.new_zeros(())
        count = tokens.size(1) - HORIZON - 1
        source = states[:, :count]
        if self.objective == "mtp":
            return torch.stack([
                F.cross_entropy(self.core.lm_head(head(source)).flatten(0, 1),
                                tokens[:, i + 2:i + 2 + count].flatten())
                for i, head in enumerate(self.offset_heads)
            ]).mean()
        prediction = source
        losses = []
        for offset in range(1, HORIZON + 1):
            observed = tokens[:, offset:offset + count]
            prediction = self.dynamics(prediction, self.core.token_embedding(observed))
            true_state = states[:, offset:offset + count].detach()
            true_logits = logits[:, offset:offset + count].detach()
            predicted_logits = F.linear(prediction, self.core.lm_head.weight.detach())
            hidden = F.smooth_l1_loss(prediction, true_state)
            kl = F.kl_div(predicted_logits.float().log_softmax(-1), true_logits.float().softmax(-1),
                          reduction="none").sum(-1).mean()
            losses.append(hidden + 0.1 * kl)
        return torch.stack(losses).mean()


def cue_batch(count, delay, load, group, rng):
    cues = torch.randint(2, (count, CUE_COUNT), generator=rng)
    noise = torch.randint(NOISE, VOCAB, (count, delay), generator=rng)
    if group == "rare":
        index = torch.randint(4, 8, (count,), generator=rng)
    else:
        index = torch.randint(min(load, 4), (count,), generator=rng)
        if group == "train" and load == 8:
            rare = torch.rand(count, generator=rng) < 0.10
            alternative = torch.randint(4, 8, (count,), generator=rng)
            index = torch.where(rare, alternative, index)
    tokens = torch.cat((torch.zeros(count, 1, dtype=torch.long), cues + 1, noise, (index + QUERY)[:, None]), 1)
    return tokens, index, cues[torch.arange(count), index]


def hmm_batch(count, length, rng):
    hidden = torch.randint(3, (count,), generator=rng)
    prior = torch.ones(count, 3) / 3
    observed, beliefs = [], []
    for _ in range(length):
        obs = torch.rand(count, generator=rng) < EMIT_ONE[hidden]
        likelihood = torch.where(obs[:, None], EMIT_ONE, 1 - EMIT_ONE)
        weights = prior * likelihood
        posterior = weights / weights.sum(1, keepdim=True)
        observed.append(obs.long())
        beliefs.append(posterior)
        prior = posterior @ TRANSITION
        hidden = torch.multinomial(TRANSITION[hidden], 1, generator=rng).squeeze(1)
    return torch.stack(observed, dim=1), torch.stack(beliefs, dim=1)


def train(args, model, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator().manual_seed(args.seed + 20_000)
    model.train()
    for step in range(1, args.steps + 1):
        if args.task == "cue":
            delay = TRAIN_DELAYS[int(torch.randint(len(TRAIN_DELAYS), (), generator=rng))]
            tokens, query, answer = (x.to(device) for x in cue_batch(args.batch, delay, args.load, "train", rng))
        else:
            tokens = hmm_batch(args.batch, 48, rng)[0].to(device)
        logits, hidden = model.core(tokens, return_hidden_states=True)
        ntp = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].flatten())
        loss = ntp
        if args.task == "cue":
            loss = 0.25 * ntp + F.cross_entropy(model.answer(hidden, query), answer)
        loss = loss + model.aux_loss(tokens, logits, hidden)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, args.steps) or step % 250 == 0:
            print(f"CAPACITY_PROGRESS {args.task} {args.objective} seed={args.seed} "
                  f"step={step} loss={float(loss.detach()):.5f}", flush=True)


@torch.inference_mode()
def evaluate_cues(args, model, device):
    rows = {}
    for delay in EVAL_DELAYS:
        rows[str(delay)] = {}
        for i, group in enumerate(("common", "rare") if args.load == 8 else ("common",)):
            rng = torch.Generator().manual_seed(44_092 + delay + 1000 * i)
            tokens, query, answer = cue_batch(args.examples, delay, args.load, group, rng)
            correct, ce = 0, 0
            for chunk, index, target in zip(tokens.split(64), query.split(64), answer.split(64), strict=True):
                _, states = model.core(chunk.to(device), return_hidden_states=True)
                outputs = model.answer(states, index.to(device))
                target = target.to(device)
                correct += int((outputs.argmax(1) == target).sum())
                ce += float(F.cross_entropy(outputs, target, reduction="sum"))
            rows[str(delay)][group] = {"accuracy": correct / args.examples, "nll": ce / args.examples}
    return {"delays": rows, "common_learning_gate_95": all(
        rows[str(delay)]["common"]["accuracy"] >= 0.95 for delay in TRAIN_DELAYS)}


@torch.inference_mode()
def belief_features(model, count, length, seed, device):
    rng = torch.Generator().manual_seed(seed)
    tokens, beliefs = hmm_batch(count, length, rng)
    states, native = [], []
    for chunk in tokens.split(64):
        logits, hidden = model.core(chunk.to(device), return_hidden_states=True)
        states.append(hidden[:, 4:].cpu().double())
        native.append(logits[:, 4:].cpu().double().log_softmax(-1))
    return torch.cat(states).flatten(0, 1), beliefs[:, 4:].flatten(0, 1).double(), torch.cat(native).flatten(0, 1)


def evaluate_beliefs(args, model, device):
    fit_x, fit_y, _ = belief_features(model, args.examples, 48, 2425, device)
    center, scale = fit_x.mean(0), fit_x.std(0, unbiased=False).clamp_min(1e-8)
    x = (fit_x - center) / scale
    covariance = x.T @ x / len(x)
    covariance.diagonal().add_(0.01)
    weights = torch.linalg.solve(covariance, x.T @ (fit_y - fit_y.mean(0)) / len(x))
    rows = {}
    for length in (48, 96):
        features, y, native = belief_features(model, args.examples, length, 9850 + length, device)
        prediction = ((features - center) / scale) @ weights + fit_y.mean(0)
        error = (prediction - y).square()
        one = y @ TRANSITION.double() @ EMIT_ONE.double()
        true_next = torch.stack((1 - one, one), dim=1)
        kl = (true_next * (true_next.log() - native)).sum(1)
        rows[str(length)] = {
            "posterior_rmse": float(error.mean().sqrt()),
            "posterior_r2": float(1 - error.sum() / (y - y.mean(0)).square().sum()),
            "native_kl_from_bayes_nats": float(kl.mean()),
        }
    return {"sequence_lengths": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("cue", "hmm"), required=True)
    parser.add_argument("--objective", choices=("gpt", "nextlat", "mtp"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--load", choices=(2, 8), type=int, default=8)
    parser.add_argument("--bits", choices=(0, 2, 4), type=int, default=0)
    args = parser.parse_args()
    if (min(args.steps, args.width, args.batch, args.examples) < 1 or args.width < 32 or args.width % 8
            or (args.task == "hmm" and args.bits)):
        parser.error("Use positive budgets, width divisible by eight and binary capacity only for cues.")
    commit = verify_upstream()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.out.is_file():
        raise ValueError("Choose an unused output file for this trial.")
    model = SequenceModel(args.objective, VOCAB if args.task == "cue" else 2, args.width, args.bits,
                          args.task == "cue").to(device)
    train(args, model, device)
    model.eval()
    scores = evaluate_cues(args, model, device) if args.task == "cue" else evaluate_beliefs(args, model, device)
    result = {k: v for k, v in vars(args).items() if k != "out"}
    result.update({"upstream_commit": commit, "parameters": sum(p.numel() for p in model.parameters()),
                   **scores})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.out)
    print("CAPACITY_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
