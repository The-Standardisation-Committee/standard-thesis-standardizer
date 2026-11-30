"""Run the engine directly on a Contract 1 JSON fixture."""
import argparse
import json
from pathlib import Path
from .llm_client import GemmaClient
from .transformer import transform_paper_to_iso


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        paper = json.loads(args.file.read_text(encoding="utf-8"))
        draft = transform_paper_to_iso(paper, GemmaClient(args.model, args.context))
        text = json.dumps(draft, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Engine error: {exc}\n")


if __name__ == "__main__":
    main()
