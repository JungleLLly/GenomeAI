from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.graph import BioKnowledgeGraph
from genome_knowledge.snapshot import export_graph_snapshot, verify_graph_snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export or verify a reproducible biological knowledge-graph snapshot."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export", help="Export graph, optional audit, and manifest.")
    export.add_argument("--input", required=True, type=Path, help="Knowledge graph JSON.")
    export.add_argument("--output-dir", required=True, type=Path, help="Snapshot directory.")
    export.add_argument("--metadata", type=Path, help="Optional JSON object with dataset/source metadata.")
    export.add_argument("--audit", type=Path, help="Optional materialization audit JSON.")

    verify = subparsers.add_parser("verify", help="Verify hashes and graph integrity.")
    verify.add_argument("--snapshot-dir", required=True, type=Path, help="Snapshot directory.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "export":
        graph = BioKnowledgeGraph.from_json(args.input.read_text(encoding="utf-8"))
        metadata = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else None
        audit = json.loads(args.audit.read_text(encoding="utf-8")) if args.audit else None
        result = export_graph_snapshot(graph, args.output_dir, metadata, audit)
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    result = verify_graph_snapshot(args.snapshot_dir)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
