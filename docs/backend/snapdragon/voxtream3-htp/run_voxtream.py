#!/usr/bin/env python3
"""Run the official VoXtream3 generator with optional per-stack HTP0 placement."""

import argparse
import ctypes
import json
import os
import select
import subprocess
import time
from contextlib import contextmanager, suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


STACKS = {
    "tt": "temp_former-q8_0.gguf",
    "dt": "dep_former-q8_0.gguf",
    "mog": "mog_head-q8_0.gguf",
    "mimi": "mimi_decoder_transformer-q8_0.gguf",
}


def htp0_devices(lib):
    lib.ggml_backend_load_all.argtypes = []
    lib.ggml_backend_load_all.restype = None
    lib.ggml_backend_load_all()
    lib.ggml_backend_dev_by_name.argtypes = [ctypes.c_char_p]
    lib.ggml_backend_dev_by_name.restype = ctypes.c_void_p
    device = lib.ggml_backend_dev_by_name(b"HTP0")
    lib.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
    lib.ggml_backend_dev_description.restype = ctypes.c_char_p
    if not device or lib.ggml_backend_dev_description(device) != b"Hexagon":
        raise RuntimeError("requested HTP0 device is unavailable")
    return (ctypes.c_void_p * 2)(device, None)


def load_generator(config, rate_config, htp_stages, verbose):
    import torch
    import llama_cpp
    from llama_cpp import llama_cpp as bindings
    from voxtream.generator import SpeechGenerator

    if not config.gguf or torch.cuda.is_available():
        raise RuntimeError("this runner requires the official CPU/GGUF generation path")

    requested = {STACKS[stage] for stage in htp_stages}
    selected = set()
    devices = htp0_devices(bindings._lib) if requested else None
    load_model = llama_cpp.llama_model_load_from_file
    log_set = llama_cpp.llama_log_set

    def load_stack(path, params):
        name = os.path.basename(os.fsdecode(path))
        if name in requested:
            params.devices = ctypes.cast(devices, ctypes.c_void_p)
            params.split_mode = llama_cpp.LLAMA_SPLIT_MODE_NONE
            params.n_gpu_layers = -1
        model = load_model(path, params)
        if model and name in requested:
            selected.add(name)
        return model

    # The official GGUF adapter constructs each stack with this low-level function.
    if requested:
        llama_cpp.llama_model_load_from_file = load_stack
    if verbose:
        llama_cpp.llama_log_set = lambda *_: None
    try:
        generator = SpeechGenerator(config, rate_config)
    finally:
        llama_cpp.llama_model_load_from_file = load_model
        llama_cpp.llama_log_set = log_set
    if requested != selected:
        raise RuntimeError(f"requested HTP0 stacks were not loaded: {sorted(requested - selected)}")
    return generator


@contextmanager
def mog_worker(generator, command):
    stats = {"requests": 0}
    if command is None:
        yield stats
        return

    import numpy as np
    import torch

    head = generator.model.mog_head
    original = head.mlp
    proc = subprocess.Popen([command], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    packet_size = 2 * 1024 * 4

    def run(x):
        if x.shape != (2, 1024) or x.device.type != "cpu":
            raise RuntimeError("MoG worker requires a CPU tensor with two CFG rows of width 1024")
        payload = x.detach().float().contiguous().numpy().astype("<f4", copy=False)
        proc.stdin.write(payload.tobytes())
        proc.stdin.flush()
        response = bytearray()
        deadline = time.monotonic() + 30
        while len(response) < packet_size:
            ready, _, _ = select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                raise RuntimeError("timed out waiting for MoG worker")
            chunk = os.read(proc.stdout.fileno(), packet_size - len(response))
            if not chunk:
                raise RuntimeError("MoG worker closed before returning a complete frame")
            response.extend(chunk)
        features = np.frombuffer(response, dtype="<f4").reshape(2, 1024)
        if not np.isfinite(features).all():
            raise RuntimeError("MoG worker returned non-finite features")
        stats["requests"] += 1
        return torch.from_numpy(features).to(dtype=x.dtype)

    try:
        head.mlp = run
        try:
            yield stats
        finally:
            head.mlp = original
        proc.stdin.close()
        if proc.wait(timeout=5):
            raise RuntimeError(f"MoG worker exited with status {proc.returncode}")
        if not stats["requests"]:
            raise RuntimeError("generation did not call the requested MoG worker")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        with suppress(BrokenPipeError):
            proc.stdin.close()
        proc.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--spk-rate-config", type=Path, required=True)
    parser.add_argument("--prompt-audio", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lib-dir", type=Path)
    parser.add_argument("--htp-stage", choices=STACKS, action="append", default=[])
    parser.add_argument("--mog-worker", type=Path, help="executable for the two-row F32 MoG pipe")
    parser.add_argument("--llama-logs", action="store_true")
    parser.add_argument("--full-stream", action="store_true")
    args = parser.parse_args()

    if args.htp_stage and not args.lib_dir:
        parser.error("--htp-stage requires --lib-dir for the Hexagon-enabled llama.cpp build")
    if args.mog_worker and "mog" in args.htp_stage:
        parser.error("use either --mog-worker or --htp-stage mog")
    worker = args.mog_worker.resolve(strict=True) if args.mog_worker else None
    if args.lib_dir:
        os.environ["LLAMA_CPP_LIB_PATH"] = str(args.lib_dir.resolve(strict=True))
    try:
        compatible = version("voxtream") == "0.3.0" and version("llama-cpp-python") == "0.3.37"
    except PackageNotFoundError:
        compatible = False
    if not compatible:
        parser.error("requires voxtream==0.3.0 and llama-cpp-python==0.3.37")

    import numpy as np
    import soundfile as sf
    from voxtream.config import SpeechGeneratorConfig
    from voxtream.utils.generator import set_seed, text_generator

    config = SpeechGeneratorConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    rate_config = json.loads(args.spk_rate_config.read_text(encoding="utf-8"))
    set_seed()
    load_start = time.perf_counter()
    generator = load_generator(config, rate_config, args.htp_stage, args.llama_logs)
    load_s = time.perf_counter() - load_start
    devices = {stage: "HTP0" if stage in args.htp_stage else "CPU" for stage in STACKS}
    if args.mog_worker:
        devices["mog"] = "worker"
    print("requested_devices " + " ".join(f"{stage}={device}" for stage, device in devices.items()), flush=True)

    text = text_generator(args.text) if args.full_stream else args.text
    frames = []
    start = time.perf_counter()
    first_packet_s = 0.0
    with mog_worker(generator, worker) as worker_stats:
        for audio, _ in generator.generate_stream(
            prompt_audio_path=args.prompt_audio, text=text, language=args.language
        ):
            if not frames:
                first_packet_s = time.perf_counter() - start
            frames.append(audio)
    elapsed = time.perf_counter() - start
    if not frames:
        raise RuntimeError("generation returned no audio")
    waveform = np.concatenate(frames)
    audio_s = len(waveform) / config.mimi_sr
    sf.write(args.output, waveform, config.mimi_sr)
    print(f"load_s={load_s:.3f} first_packet_s={first_packet_s:.3f} elapsed_s={elapsed:.3f} "
          f"audio_s={audio_s:.3f} rtf={elapsed / audio_s:.3f} frames={len(frames)} "
          f"mog_worker_requests={worker_stats['requests']}")


if __name__ == "__main__":
    main()
