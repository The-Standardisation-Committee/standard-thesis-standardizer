"""CLI argument parsing and multi-mode raw text capture (FR-01, FR-02)."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class CLIConfig:
    """Validated runtime configuration parsed from command-line flags."""

    title: str
    doc_id: str
    model: str
    output_path: Optional[str]
    input_file: Optional[str]
    top_k: int
    dry_run: bool
    eval_mode: bool
    backend: str = "ollama"
    ollama_url: str = "http://163.143.132.112:11434/api/chat"


class InputReader:
    """Handles CLI flag parsing and raw paper ingestion from file, stdin, or paste."""

    @staticmethod
    def parse_args(argv: Optional[List[str]] = None) -> CLIConfig:
        """Parses command-line arguments into a structured CLIConfig instance."""
        parser = argparse.ArgumentParser(
            prog="standard-thesis-standardizer",
            description="Standardize academic research text into ISO/IEC Directives Part 2 Markdown.",
        )
        parser.add_argument(
            "-f",
            "--file",
            dest="input_file",
            help="Path to input .txt or .md research paper file",
        )
        parser.add_argument(
            "-t",
            "--title",
            default="Untitled Standard",
            help="Target ISO document title",
        )
        parser.add_argument(
            "--doc-id",
            default="ISO/WD 2026-01",
            help="ISO working draft identifier (e.g., ISO/WD 99999)",
        )
        parser.add_argument(
            "--model",
            default="gemma4:31b",
            help="Gemma model tag (e.g., gemma4:31b or gemma4:12b for Ollama)",
        )
        parser.add_argument(
            "-o",
            "--output",
            dest="output_path",
            help="Output Markdown file path (defaults to stdout)",
        )
        parser.add_argument(
            "--top-k",
            type=int,
            default=3,
            help="Number of top-ranked ISO standards to retrieve (default: 3)",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Output Contract 1 (parsed_paper.json) without invoking Gemma",
        )
        parser.add_argument(
            "--eval",
            dest="eval_mode",
            action="store_true",
            help="Run quantitative IR and ablation evaluation on tests/dev_set.json",
        )
        parser.add_argument(
            "--backend",
            default="ollama",
            choices=["ollama", "genai"],
            help="Inference backend (default: ollama)",
        )
        parser.add_argument(
            "--ollama-url",
            default="http://163.143.132.112:11434/api/chat",
            help="Ollama chat endpoint URL",
        )

        args = parser.parse_args(argv)
        return CLIConfig(
            title=args.title,
            doc_id=args.doc_id,
            model=args.model,
            output_path=args.output_path,
            input_file=args.input_file,
            top_k=args.top_k,
            dry_run=args.dry_run,
            eval_mode=args.eval_mode,
            backend=args.backend,
            ollama_url=args.ollama_url,
        )

    @staticmethod
    def read_raw_text(config: CLIConfig) -> Tuple[str, str]:
        """Captures raw academic paper text based on the active input mode.

        Priority order:
            1. --file path (.txt / .md) -> source_mode = "file"
            2. Piped sys.stdin (not isatty) -> source_mode = "stdin"
            3. Interactive terminal paste until EOF -> source_mode = "interactive_paste"
        """
        if config.input_file:
            path = Path(config.input_file)
            if not path.exists():
                raise FileNotFoundError(f"Input file not found: {config.input_file}")
            raw_text = path.read_text(encoding="utf-8")
            source_mode = "file"
        elif not sys.stdin.isatty():
            raw_text = sys.stdin.read()
            source_mode = "stdin"
        else:
            print(
                "Paste raw paper text below. Press Ctrl+D (Linux/macOS) or Ctrl+Z then Enter (Windows) when done:",
                file=sys.stderr,
            )
            raw_text = sys.stdin.read()
            source_mode = "interactive_paste"

        if not raw_text.strip():
            raise ValueError("No input text provided. Supply --file, pipe via stdin, or paste text.")

        return raw_text, source_mode