"""Command-line runner (no Streamlit needed).

Example:  python cli.py sample_data/acme_company_profile.txt --mode rules --out reports/demo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config.settings import EXTRACTION_MODES, Settings
from exports import exporter
from llm.errors import LLMError
from service import KnowledgeGraphService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L3-09 Knowledge Graph Agent (CLI)")
    parser.add_argument("files", nargs="+", help="PDF, DOCX or TXT files")
    parser.add_argument("--mode", choices=EXTRACTION_MODES, default="auto")
    parser.add_argument("--out", help="folder for GraphML / JSON / CSV / report output")
    args = parser.parse_args(argv)

    files = []
    for name in args.files:
        path = Path(name)
        try:
            files.append((path.name, path.read_bytes()))
        except OSError as exc:
            print(f"Cannot read {name}: {exc.strerror}", file=sys.stderr)
    service = KnowledgeGraphService(Settings.from_env(), mode=args.mode)
    try:
        result = service.analyze(files)
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 2
    stats = result.to_dict()["statistics"]
    print(f"Documents: {len(result.documents)}  Entities: {len(result.entities)}  "
          f"Relationships: {len(result.relationships)}  Nodes: {stats['nodes']}  Edges: {stats['edges']}")
    for name, error in result.failed_documents:
        print(f"FAILED {name}: {error}", file=sys.stderr)
    for warning in result.warnings[:10]:
        print(f"warning: {warning}", file=sys.stderr)
    if args.out and result.kg.node_count:
        out = Path(args.out)
        exporter.save_text(out / "knowledge_graph.graphml", exporter.graphml_bytes(result.kg))
        exporter.save_text(out / "knowledge_graph.json", exporter.graph_json(result.kg))
        exporter.save_text(out / "entities.csv", exporter.entities_csv(result.entities))
        exporter.save_text(out / "relationships.csv", exporter.relationships_csv(result.relationships))
        exporter.save_text(out / "report.md", exporter.build_report_markdown(
            result.kg, result.documents, result.entities, result.relationships, result.warnings))
        print(f"Files written to {out}")
    return 0 if result.documents else 1


if __name__ == "__main__":
    raise SystemExit(main())
