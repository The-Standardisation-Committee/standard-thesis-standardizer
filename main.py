"""CLI entrypoint and end-to-end pipeline orchestrator (NFR-01, NFR-04)."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.llm_client import GemmaClient, GemmaConfig
from engine.prompts import PromptBuilder
from engine.transformer import NormativeTransformer
from ingestion.cli import CLIConfig, InputReader
from ingestion.retriever import ISORetriever
from ingestion.sanitizer import TextSanitizer
from ingestion.segmenter import SectionSegmenter
from output.assembler import ISOAssembler
from output.validator import ComplianceLinter


class ComplianceValidationError(RuntimeError):
    """Raised when the assembled ISO Markdown fails post-generation compliance linting."""

    def __init__(self, message: str, report: Dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


class PipelineOrchestrator:
    """Coordinates Contract 1 (Yuma) -> Contract 2 (Eigo) -> ISO Assembly & Linting."""

    def __init__(
        self,
        config: CLIConfig,
        style_guide: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config
        self.style_guide = style_guide or {}

    @staticmethod
    def _log_stage(stage_label: str) -> None:
        """Writes stage execution progress to stderr so stdout remains clean for piping."""
        print(f"[Pipeline] {stage_label}", file=sys.stderr)

    def run_dry(
        self, raw_text: str, source_mode: str, corpus: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Executes Stages 1-2 only and returns Contract 1 (parsed_paper.json)."""
        self._log_stage("Stage 1/2: Sanitizing copy-paste artifacts...")
        cleaned_text = TextSanitizer().clean(raw_text)

        self._log_stage("Stage 1/2: Segmenting sections and extracting references...")
        sections, references = SectionSegmenter().segment(cleaned_text)

        self._log_stage(
            f"Stage 2/2: Retrieving top-{self.config.top_k} ISO standards via TF-IDF cosine similarity..."
        )
        ranked_standards = ISORetriever(corpus).rank(sections, top_k=self.config.top_k)

        return {
            "metadata": {
                "doc_id": self.config.doc_id,
                "title": self.config.title,
                "source_mode": source_mode,
                "total_chars": len(cleaned_text),
            },
            "ranked_standards": ranked_standards,
            "sections": sections,
            "references": references,
        }

    def run_full(
        self, raw_text: str, source_mode: str, corpus: List[Dict[str, Any]]
    ) -> str:
        """Executes Stages 1-5, prints stage progress to stderr, and returns ISO Markdown."""
        # Stages 1-2: Ingestion, normalization, segmentation, and ISO RAG retrieval (Yuma)
        parsed_paper = self.run_dry(raw_text, source_mode, corpus)

        # Stages 3-4: Gemma CoT reasoning and two-pass Reflexion repair loop (Eigo)
        self._log_stage(
            f"Stage 3-4/5: Reasoning & transforming clauses with Gemma ({self.config.model})..."
        )
        gemma_config = GemmaConfig(
            model_name=self.config.model,
            backend=self.config.backend,
            ollama_url=self.config.ollama_url,
        )
        llm_client = GemmaClient(gemma_config)
        prompt_builder = PromptBuilder(style_guide=self.style_guide)
        transformer = NormativeTransformer(
            llm_client=llm_client,
            prompt_builder=prompt_builder,
        )
        iso_clauses = transformer.transform(parsed_paper)

        # Stage 5: Deterministic ISO/IEC Directives Part 2 assembly & compliance linting (Yuma)
        self._log_stage("Stage 5/5: Assembling ISO/IEC Directives Part 2 Markdown...")
        markdown_doc = ISOAssembler().assemble(parsed_paper, iso_clauses)

        self._log_stage("Stage 5/5: Linting compliance and verifying ISO grounding...")
        audit_report = ComplianceLinter().validate(markdown_doc, iso_clauses, corpus)

        if not audit_report.get("passed", False):
            raise ComplianceValidationError(
                f"ISO compliance audit failed: {json.dumps(audit_report)}",
                report=audit_report,
            )

        self._log_stage("Completed: ISO compliance audit passed with 0 errors.")
        return markdown_doc


def _load_json_file(path_str: str, required: bool = True) -> Any:
    """Loads a UTF-8 JSON configuration file from disk."""
    path = Path(path_str)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required configuration file not found: {path_str}")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_output(content: str, output_path: Optional[str]) -> None:
    """Writes final JSON or Markdown output to --output path or stdout."""
    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(content, encoding="utf-8")
        print(f"[Pipeline] Output written to {output_path}", file=sys.stderr)
    else:
        print(content)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entrypoint supporting --dry-run, --eval, and full standardization."""
    config = InputReader.parse_args(argv)

    try:
        if config.eval_mode:
            from tests.evaluator import run_ablation_report

            report = run_ablation_report(k=config.top_k)
            _write_output(report, config.output_path)
            sys.exit(0)

        corpus = _load_json_file("config/iso_corpus.json", required=True)
        style_guide = _load_json_file("config/iso_style_guide.json", required=False)

        raw_text, source_mode = InputReader.read_raw_text(config)
        orchestrator = PipelineOrchestrator(config=config, style_guide=style_guide)

        if config.dry_run:
            contract_1 = orchestrator.run_dry(raw_text, source_mode, corpus)
            _write_output(
                json.dumps(contract_1, indent=2, ensure_ascii=False),
                config.output_path,
            )
        else:
            markdown_output = orchestrator.run_full(raw_text, source_mode, corpus)
            _write_output(markdown_output, config.output_path)

    except ComplianceValidationError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:
        print(f"[Error] Pipeline execution failed: {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()