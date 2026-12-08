#!/usr/bin/env python3
"""
Python CLI implementation of llama.cpp main tool using inferna wrapper.

This replicates the functionality of build/llama.cpp/tools/main/main.cpp
in Python using the inferna wrapper.
"""

import argparse
import sys
import os
import signal
from typing import Any, List, Optional, cast

from . import llama_cpp as cy
from .token_decoder import TokenDecoder
from ..defaults import LLAMA_DEFAULT_SEED
from ..utils.platform import resolve_n_threads


class LlamaCLI:
    """Main CLI class that replicates the functionality of llama.cpp main tool."""

    def __init__(self) -> None:
        self.model: Optional[cy.LlamaModel] = None
        self.ctx: Optional[cy.LlamaContext] = None
        self.sampler: Optional[cy.LlamaSampler] = None
        self.vocab: Optional[cy.LlamaVocab] = None
        self.is_interacting = False
        self.need_insert_eot = False

        # Performance tracking
        self.t_main_start = 0
        self.n_decode = 0

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._sigint_handler)

    def _sigint_handler(self, signo: int, frame: Any) -> None:
        """Handle SIGINT (Ctrl+C) signals."""
        if signo == signal.SIGINT:
            if not self.is_interacting and hasattr(self, "interactive") and self.interactive:
                self.is_interacting = True
                self.need_insert_eot = True
            else:
                print("\n")
                self._print_performance()
                print("Interrupted by user")
                sys.exit(130)

    def _print_performance(self) -> None:
        """Print performance statistics."""
        if self.t_main_start > 0:
            t_main_end = cy.ggml_time_us()
            elapsed = (t_main_end - self.t_main_start) / 1000000.0
            if elapsed > 0:
                speed = self.n_decode / elapsed
                print(f"decoded {self.n_decode} tokens in {elapsed:.2f} s, speed: {speed:.2f} t/s")

        if self.sampler:
            self.sampler.print_perf_data()
        if self.ctx:
            self.ctx.print_perf_data()

    def _file_exists(self, path: str) -> bool:
        """Check if file exists."""
        return os.path.exists(path)

    def _file_is_empty(self, path: str) -> bool:
        """Check if file is empty."""
        try:
            return os.path.getsize(path) == 0
        except OSError:
            return True

    def _print_usage(self, prog_name: str) -> None:
        """Print usage information."""
        print("\nexample usage:\n")
        print(f'\n  text generation: {prog_name} -m your_model.gguf -p "I believe the meaning of life is" -n 128\n')
        print(f"\n  interactive:     {prog_name} -m your_model.gguf -i\n")
        print()

    def _parse_args(self) -> argparse.Namespace:
        """Parse command line arguments."""
        parser = argparse.ArgumentParser(
            description="Python implementation of llama.cpp main tool",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )

        # Model parameters
        parser.add_argument("-m", "--model", type=str, required=True, help="model path")

        # Context parameters
        parser.add_argument(
            "-c", "--ctx-size", type=int, default=4096, help="size of the prompt context (default: 4096)"
        )
        parser.add_argument(
            "-b", "--batch-size", type=int, default=2048, help="batch size for prompt processing (default: 2048)"
        )
        parser.add_argument(
            "--ubatch", type=int, default=512, help="physical batch size for prompt processing (default: 512)"
        )
        parser.add_argument(
            "--keep",
            type=int,
            default=0,
            help="number of tokens to keep from the initial prompt (default: 0, -1 = all)",
        )

        # RoPE parameters
        parser.add_argument(
            "--rope-freq-base", type=float, default=0.0, help="RoPE base frequency (default: loaded from model)"
        )
        parser.add_argument(
            "--rope-freq-scale",
            type=float,
            default=0.0,
            help="RoPE frequency scaling factor (default: loaded from model)",
        )
        parser.add_argument(
            "--yarn-ext-factor", type=float, default=-1.0, help="YaRN extrapolation mix factor (default: -1.0)"
        )
        parser.add_argument(
            "--yarn-attn-factor", type=float, default=1.0, help="YaRN magnitude scaling factor (default: 1.0)"
        )
        parser.add_argument(
            "--yarn-beta-fast", type=float, default=32.0, help="YaRN low correction dim (default: 32.0)"
        )
        parser.add_argument("--yarn-beta-slow", type=float, default=1.0, help="YaRN high correction dim (default: 1.0)")
        parser.add_argument("--yarn-orig-ctx", type=int, default=0, help="YaRN original context length (default: 0)")

        # GPU parameters
        parser.add_argument(
            "-ngl", "--n-gpu-layers", type=int, default=-1, help="number of layers to store in VRAM (-1 = use default)"
        )

        # CPU parameters
        parser.add_argument(
            "-t",
            "--threads",
            type=int,
            default=-1,
            help="number of threads to use during computation, -1 = physical cores (default: -1)",
        )
        parser.add_argument(
            "-tb",
            "--threads-batch",
            type=int,
            default=-1,
            help="number of threads to use during batch and prompt processing, -1 = physical cores (default: -1)",
        )
        parser.add_argument(
            "--no-mmap",
            action="store_true",
            help="do not memory-map model (slower load but may reduce pageouts if not using mlock)",
        )
        parser.add_argument(
            "--mlock", action="store_true", help="force system to keep model in RAM rather than swapping or compressing"
        )
        parser.add_argument("--numa", action="store_true", help="attempt optimizations that help on some NUMA systems")

        # Generation parameters
        parser.add_argument(
            "-n",
            "--n-predict",
            type=int,
            default=-1,
            help="number of tokens to predict (default: -1, -1 = infinity, -2 = until context filled)",
        )
        parser.add_argument("--top-k", type=int, default=40, help="top-k sampling (default: 40, 0 = disabled)")
        parser.add_argument("--top-p", type=float, default=0.95, help="top-p sampling (default: 0.95, 1.0 = disabled)")
        parser.add_argument("--min-p", type=float, default=0.05, help="min-p sampling (default: 0.05, 0.0 = disabled)")
        parser.add_argument(
            "--typical",
            type=float,
            default=1.0,
            help="locally typical sampling, parameter p (default: 1.0, 1.0 = disabled)",
        )
        parser.add_argument(
            "--repeat-last-n",
            type=int,
            default=64,
            help="last n tokens to consider for penalize (default: 64, 0 = disabled, -1 = ctx_size)",
        )
        parser.add_argument(
            "--repeat-penalty",
            type=float,
            default=1.1,
            help="penalize repeat sequence of tokens (default: 1.1, 1.0 = disabled)",
        )
        parser.add_argument(
            "--frequency-penalty",
            type=float,
            default=0.0,
            help="repeat alpha frequency penalty (default: 0.0, 0.0 = disabled)",
        )
        parser.add_argument(
            "--presence-penalty",
            type=float,
            default=0.0,
            help="repeat alpha presence penalty (default: 0.0, 0.0 = disabled)",
        )
        parser.add_argument(
            "--mirostat",
            type=int,
            default=0,
            help="use Mirostat sampling (default: 0, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0)",
        )
        parser.add_argument(
            "--mirostat-lr", type=float, default=0.1, help="Mirostat learning rate, parameter eta (default: 0.1)"
        )
        parser.add_argument(
            "--mirostat-ent", type=float, default=5.0, help="Mirostat target entropy, parameter tau (default: 5.0)"
        )
        parser.add_argument("--temp", type=float, default=0.8, help="temperature (default: 0.8)")
        parser.add_argument("--seed", type=int, default=-1, help="random seed (default: -1, use random seed for < 0)")

        # Prompt parameters
        parser.add_argument("-p", "--prompt", type=str, default="", help="prompt")
        parser.add_argument("-f", "--file", type=str, default="", help="prompt file to read from")
        parser.add_argument(
            "-e",
            "--escape",
            action="store_true",
            help="process prompt escapes sequences (\\n, \\r, \\t, \\', \\\", \\\\)",
        )
        parser.add_argument("--verbose-prompt", action="store_true", help="print prompt before generation")

        # Interactive parameters
        parser.add_argument("-i", "--interactive", action="store_true", help="run in interactive mode")
        parser.add_argument(
            "--interactive-first", action="store_true", help="run in interactive mode and wait for input right away"
        )
        parser.add_argument(
            "--in-prefix", type=str, default="", help="string to prefix user inputs with (default: empty)"
        )
        parser.add_argument(
            "--in-suffix", type=str, default="", help="string to suffix after user inputs with (default: empty)"
        )
        parser.add_argument("--display-prompt", action="store_true", help="print the prompt before generation")

        # Other parameters
        parser.add_argument("--embedding", action="store_true", help="run in embedding mode")
        parser.add_argument("--no-display-prompt", action="store_true", help="don't print prompt")
        parser.add_argument("--no-perf", action="store_true", help="disable performance metrics")

        return parser.parse_args()

    def _load_model(self, args: argparse.Namespace) -> None:
        """Load the model and initialize context."""
        print("llama backend init")

        # Initialize backend
        cy.llama_backend_init()
        if args.numa:
            cy.llama_numa_init(cy.GGML_NUMA_STRATEGY_DISTRIBUTE)

        # Load dynamic backends
        cy.ggml_backend_load_all()

        # Model parameters
        model_params = cy.LlamaModelParams()
        model_params.n_gpu_layers = args.n_gpu_layers
        model_params.use_mmap = not args.no_mmap
        model_params.use_mlock = args.mlock

        # Load model
        print("load the model and apply lora adapter, if any")
        self.model = cy.LlamaModel(args.model, model_params)
        if self.model is None:
            print("error: unable to load model")
            sys.exit(1)

        # Get vocabulary
        self.vocab = self.model.get_vocab()

        # Context parameters
        ctx_params = cy.LlamaContextParams()
        ctx_params.n_ctx = args.ctx_size
        ctx_params.n_batch = args.batch_size
        ctx_params.n_ubatch = args.ubatch
        ctx_params.n_threads = resolve_n_threads(args.threads)
        ctx_params.n_threads_batch = resolve_n_threads(args.threads_batch)
        ctx_params.rope_freq_base = args.rope_freq_base
        ctx_params.rope_freq_scale = args.rope_freq_scale
        ctx_params.yarn_ext_factor = args.yarn_ext_factor
        ctx_params.yarn_attn_factor = args.yarn_attn_factor
        ctx_params.yarn_beta_fast = args.yarn_beta_fast
        ctx_params.yarn_beta_slow = args.yarn_beta_slow
        ctx_params.yarn_orig_ctx = args.yarn_orig_ctx
        ctx_params.no_perf = args.no_perf

        # Create context
        self.ctx = cy.LlamaContext(self.model, ctx_params)

        # Initialize sampler
        sampler_params = cy.LlamaSamplerChainParams()
        sampler_params.no_perf = args.no_perf

        self.sampler = cy.LlamaSampler(sampler_params)
        self.sampler.add_suppress_tokens(self.vocab)

        self._add_sampling(args)

        print(f"sampler seed: {self.sampler.get_seed()}")
        print(
            f"generate: n_ctx = {self.ctx.n_ctx}, n_batch = {args.batch_size}, n_predict = {args.n_predict}, n_keep = {args.keep}"
        )

    def _add_sampling(self, args: argparse.Namespace) -> None:
        """Build the sampler chain from the sampling flags, in llama.cpp's order."""
        assert self.sampler is not None and self.ctx is not None and self.vocab is not None
        seed = LLAMA_DEFAULT_SEED if args.seed < 0 else args.seed
        last_n = self.ctx.n_ctx if args.repeat_last_n == -1 else args.repeat_last_n
        n_vocab = self.vocab.n_vocab
        if args.repeat_penalty != 1.0 or args.frequency_penalty != 0.0 or args.presence_penalty != 0.0:
            self.sampler.add_penalties(
                n_vocab, last_n, args.repeat_penalty, args.frequency_penalty, args.presence_penalty
            )
        if args.temp <= 0:
            self.sampler.add_greedy()
        elif args.mirostat == 1:
            self.sampler.add_temp(args.temp)
            self.sampler.add_mirostat(n_vocab, seed, args.mirostat_ent, args.mirostat_lr, 100)
        elif args.mirostat == 2:
            self.sampler.add_temp(args.temp)
            self.sampler.add_mirostat_v2(seed, args.mirostat_ent, args.mirostat_lr)
        else:
            if args.top_k > 0:
                self.sampler.add_top_k(args.top_k)
            if args.typical < 1.0:
                self.sampler.add_typical(args.typical, 1)
            if args.top_p < 1.0:
                self.sampler.add_top_p(args.top_p, 1)
            if args.min_p > 0.0:
                self.sampler.add_min_p(args.min_p, 1)
            self.sampler.add_temp(args.temp)
            self.sampler.add_dist(seed)

    def _load_prompt(self, args: argparse.Namespace) -> str:
        """Load prompt from file or use provided prompt."""
        prompt = args.prompt

        if args.file:
            if not self._file_exists(args.file):
                print(f"error: file '{args.file}' does not exist")
                sys.exit(1)

            with open(args.file, "r", encoding="utf-8") as f:
                prompt = f.read()

        if args.escape:
            # Process escape sequences
            prompt = prompt.replace("\\n", "\n")
            prompt = prompt.replace("\\r", "\r")
            prompt = prompt.replace("\\t", "\t")
            prompt = prompt.replace("\\'", "'")
            prompt = prompt.replace('\\"', '"')
            prompt = prompt.replace("\\\\", "\\")

        return cast(str, prompt)

    def _tokenize_prompt(self, prompt: str) -> List[int]:
        """Tokenize the prompt."""
        if not prompt:
            return []

        assert self.vocab is not None
        return self.vocab.tokenize(prompt, add_special=True, parse_special=True)

    def _generate_text(self, args: argparse.Namespace, prompt_tokens: List[int]) -> str:
        """Generate text based on the prompt.

        Existing tests construct a ``LlamaCLI`` with only some of
        ``vocab``/``ctx``/``sampler`` populated to exercise the early
        sys.exit paths, so each attribute is narrowed inline at the
        point of first use rather than asserted up front.
        """
        if not prompt_tokens:
            vocab = self.vocab
            assert vocab is not None
            if vocab.get_add_bos():
                prompt_tokens = [vocab.token_bos()]
            else:
                print("input is empty")
                sys.exit(-1)

        ctx = self.ctx
        assert ctx is not None

        # Check if prompt is too long
        if len(prompt_tokens) > ctx.n_ctx - 4:
            print(f"prompt is too long ({len(prompt_tokens)} tokens, max {ctx.n_ctx - 4})")
            sys.exit(1)

        vocab = self.vocab
        assert vocab is not None

        # Prepare batch for prompt
        batch = cy.llama_batch_get_one(prompt_tokens)

        # Start timing
        self.t_main_start = cy.ggml_time_us()

        # Process prompt
        n_past = 0
        for i in range(0, len(prompt_tokens), args.batch_size):
            n_eval = min(args.batch_size, len(prompt_tokens) - i)
            batch_tokens = prompt_tokens[i : i + n_eval]
            batch = cy.llama_batch_get_one(batch_tokens, n_past)

            try:
                ctx.decode(batch)
                n_past += n_eval
            except ValueError as e:
                print(f"error: {e}")
                sys.exit(1)

        # Generate tokens
        n_remain = args.n_predict if args.n_predict > 0 else 1000  # Default limit
        n_pos = len(prompt_tokens)

        if args.verbose_prompt:
            print(f"prompt: '{vocab.detokenize(prompt_tokens)}'")
            print(f"number of tokens in prompt = {len(prompt_tokens)}")
            for i, token in enumerate(prompt_tokens):
                piece = vocab.token_to_piece(token, special=False)
                print(f"{token:6d} -> '{piece}'")
            print()

        # Print prompt if requested
        if args.display_prompt and not args.no_display_prompt:
            print(vocab.detokenize(prompt_tokens), end="", flush=True)

        sampler = self.sampler
        assert sampler is not None

        # Generate response
        response = ""
        decoder = TokenDecoder(vocab)
        for i in range(n_remain):
            # Sample next token
            new_token_id = sampler.sample(ctx, -1)

            # Check for end of generation
            if vocab.is_eog(new_token_id):
                break

            piece = decoder.decode(new_token_id)
            response += piece
            print(piece, end="", flush=True)

            # Prepare next batch
            batch = cy.llama_batch_get_one([new_token_id], n_pos)
            n_pos += 1

            try:
                ctx.decode(batch)
                self.n_decode += 1
            except ValueError as e:
                print(f"error: {e}")
                break

        tail = decoder.flush()
        response += tail
        print(tail)  # also ends the generation line

        # Print performance
        self._print_performance()

        return response

    def _interactive_mode(self, args: argparse.Namespace) -> None:
        """Run in interactive mode."""
        print("== Running in interactive mode. ==")
        print(" - Press Ctrl+C to interject at any time.")
        print(" - Press Return to return control to the AI.")
        print(" - To return control without starting a new line, end your input with '/'.")
        print(" - If you want to submit another line, end your input with '\\'.")
        print()

        self.interactive = True
        self.is_interacting = args.interactive_first

        while True:
            if self.is_interacting:
                print("\n> ", end="", flush=True)

                # Read user input
                try:
                    user_input = input()
                except EOFError:
                    print("EOF by user")
                    break

                if not user_input:
                    continue

                # Process input
                if user_input.endswith("\\"):
                    # Multi-line input
                    user_input = user_input[:-1]
                    while True:
                        try:
                            line = input()
                            if line.endswith("\\"):
                                user_input += line[:-1]
                            else:
                                user_input += line
                                break
                        except EOFError:
                            break

                # Add input prefix/suffix
                if args.in_prefix:
                    user_input = args.in_prefix + user_input
                if args.in_suffix:
                    user_input = user_input + args.in_suffix

                # Tokenize and generate
                assert self.vocab is not None
                input_tokens = self.vocab.tokenize(user_input, add_special=False, parse_special=True)
                if input_tokens:
                    self._generate_text(args, input_tokens)

                self.is_interacting = False

    def run(self) -> int:
        """Main entry point."""
        args = self._parse_args()

        # Handle embedding mode
        if args.embedding:
            print("************")
            print("please use the 'embedding' tool for embedding calculations")
            print("************")
            return 0

        # Validate context size
        if args.ctx_size != 0 and args.ctx_size < 8:
            print("warning: minimum context size is 8, using minimum size.")
            args.ctx_size = 8

        # Load model
        self._load_model(args)

        # Load prompt
        prompt = self._load_prompt(args)

        # Tokenize prompt
        prompt_tokens = self._tokenize_prompt(prompt)

        # Run in interactive mode or generate text
        if args.interactive or args.interactive_first:
            self._interactive_mode(args)
        else:
            self._generate_text(args, prompt_tokens)

        return 0


def main() -> None:
    """Main entry point for the CLI."""
    cy.disable_logging()
    cli = LlamaCLI()
    sys.exit(cli.run())


if __name__ == "__main__":
    main()
