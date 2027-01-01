from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from genome_knowledge import BioKnowledgeGraph, query_entities, traverse_graph


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query or traverse a serialized GenomeAI biological knowledge graph."
    )
    parser.add_argument("--graph", required=True, type=Path, help="Input knowledge graph JSON.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser("query", help="Find entities by type, identifier, or name.")
    query.add_argument("--entity-type", choices=("gene", "transcript", "protein", "disease", "pathway"))
    query.add_argument("--identifier-namespace")
    query.add_argument("--identifier-value")
    query.add_argument("--name-contains")
    query.add_argument("--limit", type=int, default=100)
    query.add_argument("--output", type=Path, help="Optional JSON output file; defaults to stdout.")

    traversal = subparsers.add_parser("traverse", help="Explore evidence-backed graph paths.")
    traversal.add_argument("--start", required=True, help="Starting entity ID.")
    traversal.add_argument("--max-depth", type=int, default=1)
    traversal.add_argument("--direction", choices=("outgoing", "incoming", "both"), default="both")
    traversal.add_argument("--relation-type", action="append", dest="relation_types",
                           choices=("gene_transcript", "transcript_protein", "protein_disease",
                                    "gene_pathway", "protein_pathway"))
    traversal.add_argument("--target-entity-type", action="append", dest="target_entity_types",
                           choices=("gene", "transcript", "protein", "disease", "pathway"))
    traversal.add_argument("--max-results", type=int, default=100)
    traversal.add_argument("--output", type=Path, help="Optional JSON output file; defaults to stdout.")
    return parser


def _write_result(result: Mapping[str, Any], output: Path | None) -> None:
    """Write stable, human-readable JSON to stdout or atomically to a file."""
    payload = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\x5cn"
    if output is None:
        print(payload, end="")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\x5cn") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    args = build_parser().parse_args()
    graph = BioKnowledgeGraph.from_json(args.graph.read_text(encoding="utf-8"))

    if args.command == "query":
        entities = query_entities(
            graph,
            entity_type=args.entity_type,
            identifier_namespace=args.identifier_namespace,
            identifier_value=args.identifier_value,
            name_contains=args.name_contains,
            limit=args.limit,
        )
        result = {
            "count": len(entities),
            "entities": [
                {
                    "entity_id": item.entity_id,
                    "entity_type": item.entity_type.value,
                    "identifiers": [
                        {"namespace": identifier.namespace, "value": identifier.value}
                        for identifier in item.identifiers
                    ],
                    "preferred_name": item.preferred_name,
                    "synonyms": list(item.synonyms),
                    "attributes": dict(item.attributes),
                }
                for item in entities
            ],
        }
    else:
        result = traverse_graph(
            graph,
            args.start,
            max_depth=args.max_depth,
            direction=args.direction,
            relation_types=tuple(args.relation_types) if args.relation_types else None,
            target_entity_types=(
                tuple(args.target_entity_types) if args.target_entity_types else None
            ),
            max_results=args.max_results,
        ).to_dict()

    _write_result(result, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
