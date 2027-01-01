from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


DEFAULT_SUSPICIOUS_CODEPOINTS = {0xFFFD, *range(0x80, 0xA0)}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _unicode_details(text: str) -> list[dict[str, Any]]:
    details: dict[int, dict[str, Any]] = {}
    for char in text:
        codepoint = ord(char)
        item = details.setdefault(
            codepoint,
            {
                "codepoint": f"U+{codepoint:04X}",
                "unicode_name": unicodedata.name(char, "UNKNOWN"),
                "category": unicodedata.category(char),
                "character": char,
            },
        )
        item["count"] = item.get("count", 0) + 1
    return [details[key] for key in sorted(details)]


def _escaped(text: str) -> str:
    return text.encode("unicode_escape").decode("ascii")


def _context(text: str, start: int, end: int, radius: int) -> str:
    return _escaped(text[max(0, start - radius):min(len(text), end + radius)])


def _changed_codepoints(text: str) -> set[int]:
    return {ord(char) for char in text}


def _normalize_whitespace(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _remove_punctuation_and_whitespace(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    return "".join(
        char
        for char in normalized
        if not char.isspace()
        and not unicodedata.category(char).startswith("P")
    )


def _classify_variants(
    variants: list[str],
    changed_codepoints: set[int],
    suspicious_codepoints: set[int],
) -> str:
    unique = set(variants)
    if len(unique) <= 1:
        return "identical"
    if len({unicodedata.normalize("NFC", value) for value in unique}) == 1:
        return "unicode_normalization_only"
    if len({_normalize_whitespace(value) for value in unique}) == 1:
        return "whitespace_only"
    if len({_remove_punctuation_and_whitespace(value) for value in unique}) == 1:
        return "punctuation_or_whitespace_only"
    if changed_codepoints.intersection(suspicious_codepoints):
        return "encoding_suspect"
    return "other_text_difference"


def _compare_variants(
    variants: list[str],
    *,
    context_chars: int,
    max_changes: int,
) -> tuple[list[dict[str, Any]], set[int], Counter[int]]:
    comparisons: list[dict[str, Any]] = []
    all_changed: set[int] = set()
    frequencies: Counter[int] = Counter()

    for left_index in range(len(variants)):
        for right_index in range(left_index + 1, len(variants)):
            left = variants[left_index]
            right = variants[right_index]
            matcher = SequenceMatcher(None, left, right, autojunk=False)
            changes: list[dict[str, Any]] = []

            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    continue

                left_text = left[i1:i2]
                right_text = right[j1:j2]
                left_cps = _unicode_details(left_text)
                right_cps = _unicode_details(right_text)

                for detail in left_cps + right_cps:
                    cp = int(detail["codepoint"][2:], 16)
                    all_changed.add(cp)
                    frequencies[cp] += detail["count"]

                if len(changes) < max_changes:
                    changes.append(
                        {
                            "operation": tag,
                            "left_span": [i1, i2],
                            "right_span": [j1, j2],
                            "left_text_escaped": _escaped(left_text),
                            "right_text_escaped": _escaped(right_text),
                            "left_codepoints": left_cps,
                            "right_codepoints": right_cps,
                            "left_context_escaped": _context(
                                left, i1, i2, context_chars
                            ),
                            "right_context_escaped": _context(
                                right, j1, j2, context_chars
                            ),
                        }
                    )

            comparisons.append(
                {
                    "left_variant_index": left_index,
                    "right_variant_index": right_index,
                    "left_length": len(left),
                    "right_length": len(right),
                    "similarity": round(matcher.ratio(), 6),
                    "change_count": sum(
                        1 for tag, *_ in matcher.get_opcodes() if tag != "equal"
                    ),
                    "changes_truncated": (
                        sum(1 for tag, *_ in matcher.get_opcodes() if tag != "equal")
                        > max_changes
                    ),
                    "changes": changes,
                }
            )

    return comparisons, all_changed, frequencies


def audit_conflicts(
    input_path: Path,
    audit_path: Path,
    output_path: Path,
    *,
    suspicious_codepoints: set[int] | None = None,
    context_chars: int = 32,
    max_changes_per_pair: int = 100,
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    audit_path = audit_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not audit_path.is_file():
        raise FileNotFoundError(audit_path)
    if output_path in {input_path, audit_path}:
        raise ValueError("Output path must differ from both input files")
    if context_chars < 0:
        raise ValueError("context_chars must be non-negative")
    if max_changes_per_pair < 1:
        raise ValueError("max_changes_per_pair must be at least 1")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    conflicts = audit.get("conflicts")
    if not isinstance(conflicts, list):
        raise ValueError("Duplicate audit must contain a conflicts list")

    expected_source_hash = audit.get("source_sha256")
    actual_source_hash = _sha256_file(input_path)
    if expected_source_hash != actual_source_hash:
        raise ValueError(
            "Source SHA-256 does not match duplicate audit: "
            f"expected={expected_source_hash!r}, actual={actual_source_hash}"
        )

    requested_lines: set[int] = set()
    for group in conflicts:
        lines = group.get("source_lines")
        hashes = group.get("record_sha256")
        if not isinstance(lines, list) or not isinstance(hashes, list):
            raise ValueError("Each conflict must contain source_lines and record_sha256")
        if len(lines) != len(hashes):
            raise ValueError(
                f"PMID {group.get('pmid')}: source_lines/hash count mismatch"
            )
        for line_number in lines:
            if not isinstance(line_number, int) or line_number < 1:
                raise ValueError(f"Invalid source line number: {line_number!r}")
            requested_lines.add(line_number)

    records_by_line: dict[int, dict[str, Any]] = {}
    with input_path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if line_number not in requested_lines or not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"{input_path}:{line_number}: invalid UTF-8 JSONL record"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{input_path}:{line_number}: record must be an object")
            records_by_line[line_number] = row

    missing_lines = sorted(requested_lines - records_by_line.keys())
    if missing_lines:
        raise ValueError(f"Conflict source lines not found or blank: {missing_lines[:20]}")

    suspicious = (
        set(DEFAULT_SUSPICIOUS_CODEPOINTS)
        if suspicious_codepoints is None
        else set(suspicious_codepoints) | set(DEFAULT_SUSPICIOUS_CODEPOINTS)
    )

    category_counts: Counter[str] = Counter()
    field_category_counts: dict[str, Counter[str]] = {
        "title": Counter(),
        "abstract": Counter(),
    }
    changed_codepoint_counts: Counter[int] = Counter()
    results: list[dict[str, Any]] = []

    for group in conflicts:
        pmid = str(group.get("pmid", ""))
        lines = group["source_lines"]
        hashes = group["record_sha256"]
        rows = [records_by_line[line] for line in lines]

        for line_number, expected_hash, row in zip(lines, hashes, rows):
            actual_hash = _sha256_text(_canonical_json(row))
            if actual_hash != expected_hash:
                raise ValueError(
                    f"PMID {pmid}, line {line_number}: canonical record hash mismatch"
                )
            row_pmid = row.get("pmid")
            if str(row_pmid).strip() != pmid:
                raise ValueError(
                    f"PMID {pmid}, line {line_number}: record PMID mismatch"
                )

        field_reports: dict[str, Any] = {}
        field_group_categories: list[str] = []
        group_changed: set[int] = set()

        for field in ("title", "abstract"):
            variants = sorted({_as_text(row.get(field)) for row in rows})
            comparisons, changed, frequencies = _compare_variants(
                variants,
                context_chars=context_chars,
                max_changes=max_changes_per_pair,
            )
            category = _classify_variants(variants, changed, suspicious)
            field_category_counts[field][category] += 1
            field_group_categories.append(category)
            group_changed.update(changed)
            changed_codepoint_counts.update(frequencies)

            field_reports[field] = {
                "variant_count": len(variants),
                "category": category,
                "variants_escaped": [_escaped(value) for value in variants],
                "variants_unicode": [
                    _unicode_details(value) for value in variants
                ],
                "comparisons": comparisons,
            }

        if "encoding_suspect" in field_group_categories:
            group_category = "encoding_suspect"
        elif "other_text_difference" in field_group_categories:
            group_category = "other_text_difference"
        elif "punctuation_or_whitespace_only" in field_group_categories:
            group_category = "punctuation_or_whitespace_only"
        elif "whitespace_only" in field_group_categories:
            group_category = "whitespace_only"
        elif "unicode_normalization_only" in field_group_categories:
            group_category = "unicode_normalization_only"
        else:
            group_category = "identical"

        category_counts[group_category] += 1
        results.append(
            {
                "pmid": pmid,
                "source_lines": lines,
                "record_count": group.get("record_count", len(rows)),
                "title_variants": field_reports["title"]["variant_count"],
                "abstract_variants": field_reports["abstract"]["variant_count"],
                "category": group_category,
                "changed_codepoints": [
                    {
                        "codepoint": f"U+{cp:04X}",
                        "unicode_name": unicodedata.name(chr(cp), "UNKNOWN"),
                        "category": unicodedata.category(chr(cp)),
                    }
                    for cp in sorted(group_changed)
                ],
                "fields": field_reports,
            }
        )

    report = {
        "tool": "audit_pubmed_conflict_unicode",
        "version": 1,
        "source": str(input_path),
        "source_sha256": actual_source_hash,
        "duplicate_audit": str(audit_path),
        "duplicate_audit_conflict_groups": len(conflicts),
        "classification_counts": dict(sorted(category_counts.items())),
        "field_classification_counts": {
            field: dict(sorted(counts.items()))
            for field, counts in field_category_counts.items()
        },
        "changed_codepoint_frequency": [
            {
                "codepoint": f"U+{cp:04X}",
                "unicode_name": unicodedata.name(chr(cp), "UNKNOWN"),
                "category": unicodedata.category(chr(cp)),
                "count": count,
            }
            for cp, count in changed_codepoint_counts.most_common()
        ],
        "suspicious_codepoints": [
            f"U+{cp:04X}" for cp in sorted(suspicious)
        ],
        "policy": {
            "source_mutated": False,
            "records_repaired": False,
            "automatic_version_selection": False,
            "classification_is_heuristic": True,
            "non_ascii_characters_are_not_automatically_errors": True,
        },
        "groups": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def _parse_codepoint(value: str) -> int:
    normalized = value.strip().upper()
    if normalized.startswith("U+"):
        normalized = normalized[2:]
    try:
        codepoint = int(normalized, 16)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid Unicode codepoint: {value!r}"
        ) from exc
    if not 0 <= codepoint <= 0x10FFFF:
        raise argparse.ArgumentTypeError(
            f"Unicode codepoint out of range: {value!r}"
        )
    return codepoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Unicode and character-difference audit for quarantined "
            "PubMed PMID conflicts."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Normalized UTF-8 PubMed JSONL.")
    parser.add_argument("--audit", type=Path, required=True, help="Duplicate audit JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Unicode diagnostic JSON.")
    parser.add_argument(
        "--suspicious-codepoint",
        action="append",
        type=_parse_codepoint,
        default=None,
        metavar="HEX",
        help="Additional codepoint to flag, e.g. 7AC4 or U+201A; repeat as needed.",
    )
    parser.add_argument("--context-chars", type=int, default=32)
    parser.add_argument("--max-changes-per-pair", type=int, default=100)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_conflicts(
            args.input,
            args.audit,
            args.output,
            suspicious_codepoints=(
                set(args.suspicious_codepoint)
                if args.suspicious_codepoint is not None
                else None
            ),
            context_chars=args.context_chars,
            max_changes_per_pair=args.max_changes_per_pair,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "result": "PASS",
                "total_conflict_groups": report["duplicate_audit_conflict_groups"],
                "classification_counts": report["classification_counts"],
                "changed_codepoint_count": len(
                    report["changed_codepoint_frequency"]
                ),
                "output": str(args.output.resolve()),
                "source_sha256": report["source_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
