"""inferna CLI: inferna [command] (or python -m inferna [command])"""

import argparse
import contextlib
import os
import platform
import sys
from typing import Any, Dict, Iterator, cast


@contextlib.contextmanager
def _silence_stderr() -> Iterator[None]:
    """Redirect fd 2 to /dev/null for native libs that bypass log callbacks."""
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        os.close(devnull)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


from .api import Response

from .defaults import (
    LLAMA_DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    DEFAULT_MIN_P,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_GPU_LAYERS,
    DEFAULT_N_THREADS,
    DEFAULT_N_THREADS_BATCH,
)


def _add_thread_args(parser: argparse.ArgumentParser) -> None:
    """Add -t/--threads and -tb/--threads-batch, matching llama.cpp's flags."""
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=DEFAULT_N_THREADS,
        help="Threads for generation, -1 = physical cores (default: %(default)s)",
    )
    parser.add_argument(
        "-tb",
        "--threads-batch",
        type=int,
        default=DEFAULT_N_THREADS_BATCH,
        help="Threads for prompt processing, -1 = physical cores (default: %(default)s)",
    )


def _print_stats_table(stats: Any) -> None:
    """Print a formatted table of generation statistics to stderr."""
    if stats is None:
        return
    rows = [
        ("Prompt tokens", str(stats.prompt_tokens)),
        ("Generated tokens", str(stats.generated_tokens)),
    ]
    if stats.prompt_time > 0:
        rows.append(("Prompt eval time", f"{stats.prompt_time:.2f} s"))
    if stats.generation_time > 0:
        rows.append(("Generation time", f"{stats.generation_time:.2f} s"))
    rows.append(("Total time", f"{stats.total_time:.2f} s"))
    rows.append(("Tokens/second", f"{stats.tokens_per_second:.2f}"))

    key_width = max(len(r[0]) for r in rows)
    val_width = max(len(r[1]) for r in rows)
    width = key_width + val_width + 5  # " | " + padding
    line = "-" * width
    print(line, file=sys.stderr)
    for key, val in rows:
        print(f"  {key:<{key_width}} | {val:>{val_width}}", file=sys.stderr)
    print(line, file=sys.stderr)


def _stream_and_collect_stats(llm: Any, chunks: Iterator[str]) -> Any:
    """Consume a streaming iterator, print chunks, then return stats from the LLM."""
    for chunk in chunks:
        print(chunk, end="", flush=True)
    print()
    return llm._last_stream_stats


def _parse_system_info(info_str: str) -> dict[str, str]:
    """Parse 'KEY = VALUE | KEY2 = VALUE2 |' format into a dict."""
    result = {}
    for part in info_str.split("|"):
        part = part.strip()
        if "=" in part:
            key, val = part.split("=", 1)
            result[key.strip()] = val.strip()
    return result


def _cpu_features_from_info(info: dict[str, str]) -> list[str]:
    """Extract enabled CPU features from system info dict."""
    cpu_keys = [
        "NEON",
        "AVX",
        "AVX2",
        "AVX512",
        "FMA",
        "ARM_FMA",
        "F16C",
        "FP16_VA",
        "DOTPROD",
        "SSE3",
        "WASM_SIMD",
        "VSX",
    ]
    features = []
    for key in cpu_keys:
        for info_key, val in info.items():
            if info_key.strip().endswith(key) and val == "1":
                features.append(key)
                break
    return features


def _get_built_backends() -> list[str]:
    """Return GPU backend names enabled at build time."""
    from ._internal import build_config

    _names = {
        "cuda": "CUDA",
        "vulkan": "Vulkan",
        "metal": "Metal",
        "hip": "HIP",
        "sycl": "SYCL",
        "opencl": "OpenCL",
        "blas": "BLAS",
    }
    return [name for attr, name in _names.items() if build_config.backend_enabled(attr)]


def _get_loaded_backends() -> list[str]:
    """Return GPU backend names currently registered in the ggml registry."""
    try:
        from .llama import llama_cpp as cy

        return [r for r in cy.ggml_backend_reg_names() if r not in ("CPU",)]
    except Exception:
        return []


def _get_build_info() -> Dict[str, Any]:
    """Load build info if available."""
    from ._internal import build_config

    versions: Dict[str, Any] = build_config.versions()
    return versions


def cmd_info() -> int:
    """Print build and backend information."""
    from . import __version__

    print(f"inferna {__version__}")
    print(f"Python {platform.python_version()} ({platform.platform()})")
    build_info = _get_build_info()
    print()

    # llama.cpp
    print("llama.cpp:")
    try:
        from .llama import llama_cpp as cy

        cy.disable_logging()
        with _silence_stderr():
            cy.llama_backend_init()
            cy.ggml_backend_load_all()
        llama_ver = build_info.get("llama_cpp_version", "unknown")
        print(f"  version:       {llama_ver}")
        print(f"  library:       {cy.llama_version()}")
        print(f"  ggml version:  {cy.ggml_version()}")
        print(f"  ggml commit:   {cy.ggml_commit()}")
        built = _get_built_backends()
        print(f"  built:         {', '.join(built) if built else 'CPU only'}")
        print(f"  registries:    {', '.join(cy.ggml_backend_reg_names())}")
        devices = cy.ggml_backend_dev_info()
        if devices:
            print("  devices:")
            for dev in devices:
                print(f"    {dev['name']:20s} [{dev['type']:5s}]  {dev['description']}")
        print(f"  GPU offload:   {cy.llama_supports_gpu_offload()}")
        print(f"  MMAP support:  {cy.llama_supports_mmap()}")
        print(f"  MLOCK support: {cy.llama_supports_mlock()}")
        print(f"  RPC support:   {cy.llama_supports_rpc()}")
    except Exception as e:
        print(f"  not available ({e})")

    print()

    # whisper.cpp
    print("whisper.cpp:")
    try:
        # whisper_cpp is a compiled nanobind module; import via importlib
        # because the static type stubs don't expose it as an attribute.
        import importlib

        whisper_cpp = importlib.import_module(".whisper.whisper_cpp", package="inferna")

        whisper_cpp.disable_logging()
        # Load backends so whisper sees GPU registries (mirrors what
        # every upstream whisper.cpp example does in main())
        with _silence_stderr():
            whisper_cpp.ggml_backend_load_all()

        info_str = whisper_cpp.print_system_info()
        whisper_ver = build_info.get("whisper_cpp_version", "unknown")
        print(f"  version:       {whisper_ver}")
        print(f"  ggml version:  {build_info.get('whisper_cpp_ggml_version', whisper_cpp.version())}")
        info = _parse_system_info(info_str)
        features = _cpu_features_from_info(info)
        built = _get_built_backends()
        loaded = _get_loaded_backends()
        print(f"  built:         {', '.join(built) if built else 'CPU only'}")
        print(f"  backends:      {', '.join(loaded) if loaded else 'CPU'}")
        if features:
            print(f"  CPU features:  {', '.join(features)}")
    except Exception as e:
        print(f"  not available ({e})")

    print()

    # stable-diffusion.cpp
    print("stable-diffusion.cpp:")
    try:
        from .sd import (
            get_system_info,
            ggml_backend_load_all as sd_load_backends,
            set_log_callback as sd_set_log_callback,
        )

        sd_set_log_callback(lambda level, text: None)
        # Load backends so sd sees GPU registries
        with _silence_stderr():
            sd_load_backends()

        sd_ver = build_info.get("stable_diffusion_cpp_version", "unknown")
        print(f"  version:       {sd_ver}")
        print(f"  ggml version:  {build_info.get('stable_diffusion_cpp_ggml_version', 'unknown')}")
        info_str = get_system_info()
        info = _parse_system_info(info_str)
        features = _cpu_features_from_info(info)
        built = _get_built_backends()
        loaded = _get_loaded_backends()
        print(f"  built:         {', '.join(built) if built else 'CPU only'}")
        print(f"  backends:      {', '.join(loaded) if loaded else 'CPU'}")
        if features:
            print(f"  CPU features:  {', '.join(features)}")
    except Exception as e:
        print(f"  not available ({e})")

    return 0


def cmd_version() -> int:
    """Print version."""
    from . import __version__

    print(__version__)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Generate text from a prompt."""
    from .api import GenerationConfig, LLM, complete

    # Read prompt from arg, file, or stdin
    if args.prompt:
        prompt = args.prompt
    elif args.file:
        with open(args.file) as f:
            prompt = f.read()
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        print("Error: provide a prompt via -p, -f, or stdin", file=sys.stderr)
        return 1

    config = GenerationConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.ctx_size,
        n_threads=args.threads,
        n_threads_batch=args.threads_batch,
        seed=args.seed,
    )

    try:
        if args.stream:
            with LLM(args.model, config=config, verbose=args.verbose) as llm:
                stream_iter = cast(Iterator[str], llm(prompt, stream=True))
                stats = _stream_and_collect_stats(llm, stream_iter)
            if args.stats and stats is not None:
                _print_stats_table(stats)
        else:
            response = cast(Response, complete(prompt, args.model, config, verbose=args.verbose))
            if args.json:
                print(response.to_json())
            else:
                print(response)
            if args.stats:
                _print_stats_table(response.stats)
    except KeyboardInterrupt:
        print("\nInterrupted", file=sys.stderr)
        return 130

    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """Chat with a model."""
    from . import __version__
    import os

    model_name = os.path.basename(args.model)
    left = f"inferna v{__version__} chat"
    right = model_name
    try:
        cols = os.get_terminal_size().columns
    except OSError:
        cols = 80
    print(f"{left}{right:>{cols - len(left)}}")

    if args.prompt:
        # Single-turn mode via high-level API
        from .api import GenerationConfig, LLM, chat

        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})

        config = GenerationConfig(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            repeat_penalty=args.repeat_penalty,
            n_gpu_layers=args.n_gpu_layers,
            n_ctx=args.ctx_size,
            n_threads=args.threads,
            n_threads_batch=args.threads_batch,
            seed=args.seed,
        )

        if args.stream:
            with LLM(args.model, config=config, verbose=args.verbose) as llm:
                stream_iter = cast(Iterator[str], llm.chat(messages, stream=True, template=args.template))
                stats = _stream_and_collect_stats(llm, stream_iter)
            if args.stats and stats is not None:
                _print_stats_table(stats)
        else:
            response = cast(
                Response,
                chat(messages, args.model, config, verbose=args.verbose, template=args.template),
            )
            if args.json:
                print(response.to_json())
            else:
                print(response)
            if args.stats:
                _print_stats_table(response.stats)
    else:
        # Interactive mode - delegate to llama.chat
        argv = [
            "inferna chat",
            "-m",
            args.model,
            "-c",
            str(args.ctx_size),
            "-ngl",
            str(args.n_gpu_layers),
            "-n",
            str(args.max_tokens),
            "--temperature",
            str(args.temperature),
            "--top-k",
            str(args.top_k),
            "--top-p",
            str(args.top_p),
            "--min-p",
            str(args.min_p),
            "--repeat-penalty",
            str(args.repeat_penalty),
            "--seed",
            str(args.seed),
            "-t",
            str(args.threads),
            "-tb",
            str(args.threads_batch),
        ]
        if args.no_stream:
            argv.append("--no-stream")
        if args.stats:
            argv.append("--stats")
        sys.argv = argv
        from .llama.chat import main as chat_main

        chat_main()

    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    """Compute text embeddings."""
    from .embedder import Embedder

    embedder = Embedder(
        args.model,
        n_ctx=args.ctx_size,
        n_gpu_layers=args.n_gpu_layers,
        pooling=args.pooling,
        normalize=not args.no_normalize,
    )

    # --dim: print dimensions and exit
    if args.dim:
        print(embedder.dimension)
        return 0

    # Collect texts
    texts = []
    if args.text:
        texts.extend(args.text)
    if args.file:
        with open(args.file) as f:
            texts.extend(line.strip() for line in f if line.strip())
    if not sys.stdin.isatty():
        texts.extend(line.strip() for line in sys.stdin if line.strip())

    # --similarity: rank texts by cosine similarity to query
    if args.similarity:
        if not texts:
            print("Error: provide texts to rank via -t, -f, or stdin", file=sys.stderr)
            return 1
        query_emb = embedder.embed(args.similarity)
        text_embs = embedder.embed_batch(texts)
        # Cosine similarity (embeddings are already normalized by default)
        scores = []
        for text, emb in zip(texts, text_embs):
            dot = sum(a * b for a, b in zip(query_emb, emb))
            scores.append((dot, text))
        scores.sort(reverse=True)
        for score, text in scores:
            if score < args.threshold:
                break
            print(f"{score:6.4f}  {text}")
        return 0

    # Default: output raw embeddings as JSON
    if not texts:
        print("Error: provide text via -t, -f, or stdin", file=sys.stderr)
        return 1

    import json

    embeddings = embedder.embed_batch(texts)
    # embed_batch may return numpy arrays or plain lists; only call
    # tolist() on the array variant.
    print(json.dumps([e.tolist() if hasattr(e, "tolist") else list(e) for e in embeddings]))
    return 0


def _delegate(module_path: str, import_name: str = "main") -> int:
    """Delegate to a sub-module's main(), stripping the subcommand from sys.argv."""
    sys.argv = ["inferna " + sys.argv[1]] + sys.argv[2:]
    import importlib

    mod = importlib.import_module(module_path, package="inferna")
    result = getattr(mod, import_name)()
    return int(result) if result is not None else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="inferna",
        description="inferna CLI",
    )
    subparsers = parser.add_subparsers(dest="command")

    # -- info / version ---------------------------------------------------
    subparsers.add_parser("info", help="Show build and backend information")
    subparsers.add_parser("version", help="Show version")

    # -- generate (alias: gen) --------------------------------------------
    gen_parser = subparsers.add_parser("generate", aliases=["gen"], help="Generate text from a prompt")
    gen_parser.add_argument("-m", "--model", required=True, help="Path to GGUF model")
    gen_parser.add_argument("-p", "--prompt", help="Text prompt")
    gen_parser.add_argument("-f", "--file", help="Read prompt from file")
    gen_parser.add_argument(
        "-n",
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum tokens to generate (default: %(default)s)",
    )
    gen_parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature (default: %(default)s)"
    )
    gen_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k sampling (default: %(default)s)")
    gen_parser.add_argument(
        "--top-p", type=float, default=DEFAULT_TOP_P, help="Top-p (nucleus) sampling (default: %(default)s)"
    )
    gen_parser.add_argument(
        "--min-p", type=float, default=DEFAULT_MIN_P, help="Min-p sampling threshold (default: %(default)s)"
    )
    gen_parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=DEFAULT_REPEAT_PENALTY,
        help="Repetition penalty, 1.0 = disabled (default: %(default)s)",
    )
    gen_parser.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=DEFAULT_N_GPU_LAYERS,
        help="Number of layers to offload to GPU, -1 = all (default: %(default)s)",
    )
    gen_parser.add_argument("-c", "--ctx-size", type=int, default=None, help="Context size in tokens (default: auto)")
    _add_thread_args(gen_parser)
    gen_parser.add_argument(
        "--seed", type=int, default=LLAMA_DEFAULT_SEED, help="Random seed, 0xFFFFFFFF = random (default: %(default)s)"
    )
    gen_parser.add_argument("--stream", action="store_true", help="Stream output tokens")
    gen_parser.add_argument("--json", action="store_true", help="Output as JSON")
    gen_parser.add_argument("--stats", action="store_true", help="Show session statistics on exit")
    gen_parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    # -- chat -------------------------------------------------------------
    chat_parser = subparsers.add_parser("chat", help="Chat with a model")
    chat_parser.add_argument("-m", "--model", required=True, help="Path to GGUF model")
    chat_parser.add_argument("-p", "--prompt", help="Single-turn message (omit for interactive)")
    chat_parser.add_argument("-s", "--system", help="System prompt")
    chat_parser.add_argument("--template", help="Chat template (e.g. chatml, llama3)")
    chat_parser.add_argument(
        "-n",
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum tokens per response (default: %(default)s)",
    )
    chat_parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature (default: %(default)s)"
    )
    chat_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k sampling (default: %(default)s)")
    chat_parser.add_argument(
        "--top-p", type=float, default=DEFAULT_TOP_P, help="Top-p (nucleus) sampling (default: %(default)s)"
    )
    chat_parser.add_argument(
        "--min-p", type=float, default=DEFAULT_MIN_P, help="Min-p sampling threshold (default: %(default)s)"
    )
    chat_parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=DEFAULT_REPEAT_PENALTY,
        help="Repetition penalty, 1.0 = disabled (default: %(default)s)",
    )
    chat_parser.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=DEFAULT_N_GPU_LAYERS,
        help="Number of layers to offload to GPU, -1 = all (default: %(default)s)",
    )
    chat_parser.add_argument(
        "-c", "--ctx-size", type=int, default=2048, help="Context size in tokens (default: %(default)s)"
    )
    _add_thread_args(chat_parser)
    chat_parser.add_argument(
        "--seed", type=int, default=LLAMA_DEFAULT_SEED, help="Random seed, 0xFFFFFFFF = random (default: %(default)s)"
    )
    chat_parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream output tokens (single-turn with -p; interactive streams by default)",
    )
    chat_parser.add_argument(
        "--no-stream", action="store_true", help="Buffer full response before printing in interactive mode"
    )
    chat_parser.add_argument("--json", action="store_true", help="Output as JSON")
    chat_parser.add_argument("--stats", action="store_true", help="Show session statistics on exit")
    chat_parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    # -- embed ------------------------------------------------------------
    embed_parser = subparsers.add_parser("embed", help="Compute text embeddings")
    embed_parser.add_argument("-m", "--model", required=True, help="Path to GGUF embedding model")
    embed_parser.add_argument("-t", "--text", action="append", help="Text to embed (repeatable)")
    embed_parser.add_argument("-f", "--file", help="Read texts from file (one per line)")
    embed_parser.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=DEFAULT_N_GPU_LAYERS,
        help="Number of layers to offload to GPU, -1 = all (default: %(default)s)",
    )
    embed_parser.add_argument(
        "-c", "--ctx-size", type=int, default=512, help="Context size in tokens (default: %(default)s)"
    )
    embed_parser.add_argument(
        "--pooling", default="mean", choices=["mean", "cls", "last"], help="Pooling strategy (default: mean)"
    )
    embed_parser.add_argument("--no-normalize", action="store_true", help="Skip L2 normalization of embeddings")
    embed_parser.add_argument("--dim", action="store_true", help="Print embedding dimensions and exit")
    embed_parser.add_argument("--similarity", metavar="QUERY", help="Rank texts by similarity to QUERY")
    embed_parser.add_argument(
        "--threshold", type=float, default=0.0, help="Minimum similarity score to display (default: 0.0)"
    )

    # -- delegation commands ----------------------------------------------
    # add_help=False so --help passes through to the delegate's own parser
    subparsers.add_parser("transcribe", help="Speech-to-text transcription", add_help=False)
    subparsers.add_parser("tts", help="Text-to-speech synthesis", add_help=False)
    subparsers.add_parser("sd", help="Stable Diffusion image generation", add_help=False)
    subparsers.add_parser("memory", help="Estimate GPU memory requirements", add_help=False)

    # Parse only the known args so delegation commands can pass through
    args, remaining = parser.parse_known_args()

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "info":
        cmd_info()
    elif args.command == "version":
        cmd_version()
    elif args.command in ("generate", "gen"):
        return cmd_generate(args)
    elif args.command == "chat":
        return cmd_chat(args)
    elif args.command == "embed":
        return cmd_embed(args)
    elif args.command == "transcribe":
        return _delegate(".whisper.cli")
    elif args.command == "tts":
        return _delegate(".llama.tts")
    elif args.command == "sd":
        return _delegate(".sd.__main__")
    elif args.command == "memory":
        return _delegate(".memory")

    return 0


if __name__ == "__main__":
    from inferna._internal.cli_exit import cli_runtime

    with cli_runtime():
        sys.exit(main() or 0)
