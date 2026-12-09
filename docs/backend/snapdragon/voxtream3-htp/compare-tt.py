#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np

N_STATES = 6
CODEBOOK = 2050
N_LOGITS = N_STATES * CODEBOOK
N_HIDDEN = 1024


def read_replay(path):
    row_bytes = 2 * (N_LOGITS + N_HIDDEN) * np.dtype("<f4").itemsize
    size = path.stat().st_size
    if size == 0 or size % row_bytes:
        raise ValueError(f"invalid replay size: {path}")
    data = np.fromfile(path, dtype="<f4").reshape(-1, 2, N_LOGITS + N_HIDDEN)
    if not np.isfinite(data).all():
        raise ValueError(f"non-finite replay: {path}")
    return data


def errors(reference, candidate):
    reference = reference.astype(np.float64)
    candidate = candidate.astype(np.float64)
    delta = reference - candidate
    rmse = float(np.sqrt(np.mean(delta * delta)))
    reference_rms = float(np.sqrt(np.mean(reference * reference)))
    return {
        "max_abs": float(np.abs(delta).max()),
        "rmse": rmse,
        "relative_rmse": rmse / reference_rms if reference_rms else None,
    }


def top1_agreement(reference, candidate):
    return float(np.mean(reference.argmax(axis=-1) == candidate.argmax(axis=-1)))


def main():
    parser = argparse.ArgumentParser(description="Compare two TT replay dumps")
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    reference = read_replay(args.reference)
    candidate = read_replay(args.candidate)
    if reference.shape != candidate.shape:
        parser.error(f"replay shapes differ: {reference.shape} vs {candidate.shape}")

    ref_logits = reference[..., :N_LOGITS].reshape(-1, 2, N_STATES, CODEBOOK)
    out_logits = candidate[..., :N_LOGITS].reshape(ref_logits.shape)
    ref_cfg = 2 * ref_logits[:, 0] - ref_logits[:, 1]
    out_cfg = 2 * out_logits[:, 0] - out_logits[:, 1]
    ref_duration = np.logaddexp.reduce(ref_logits[:, 0], axis=-1)
    out_duration = np.logaddexp.reduce(out_logits[:, 0], axis=-1)
    result = {
        "frames": len(reference),
        "hidden": errors(reference[..., N_LOGITS:], candidate[..., N_LOGITS:]),
        "joint_logits": errors(ref_logits, out_logits),
        "duration_top1_agreement": top1_agreement(ref_duration, out_duration),
        "cfg_logits": errors(ref_cfg, out_cfg),
        "cfg_semantic_top1_agreement_by_state": np.mean(
            ref_cfg.argmax(axis=-1) == out_cfg.argmax(axis=-1), axis=0
        ).tolist(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
