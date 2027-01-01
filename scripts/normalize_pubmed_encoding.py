from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _normalize_value(
    value: Any,
    *,
    path: str,
    line_number: int,
    pmid: str | None,
    events: list[dict[str, Any]],
    counts: Counter[str],
) -> Any:
    """Replace surrogateescaped bytes in JSON strings without losing byte evidence."""
    if isinstance(value, str):
        output: list[str] = []
        for char_offset, char in enumerate(value):
            codepoint = ord(char)
            if 0xDC80 <= codepoint <= 0xDCFF:
                byte = codepoint - 0xDC00
                try:
                    replacement = bytes([byte]).decode("cp1252")
                    action = "mapped_cp1252"
                    counts["cp1252_mapped_bytes"] += 1
                except UnicodeDecodeError:
                    # CP1252 leaves 0x81, 0x8D and 0x90 undefined.
                    # Preserve the byte value as its corresponding C1 code point.
                    replacement = chr(byte)
                    action = "preserved_as_c1"
                    counts["undefined_bytes_preserved"] += 1
                    counts[f"undefined_byte_0x{byte:02X}"] += 1

                events.append(
                    {
                        "line": line_number,
                        "pmid": pmid,
                        "json_path": path,
                        "string_char_offset": char_offset,
                        "original_byte_hex": f"0x{byte:02X}",
                        "action": action,
                        "replacement": replacement,
                        "replacement_codepoint": f"U+{ord(replacement):04X}",
                    }
                )
                output.append(replacement)
            else:
                output.append(char)
        return "".join(output)

    if isinstance(value, list):
        return [
            _normalize_value(
                item,
                path=f"{path}[{index}]",
                line_number=line_number,
                pmid=pmid,
                events=events,
                counts=counts,
            )
            for index, item in enumerate(value)
        ]

    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            normalized_key = _normalize_value(
                key,
                path=f"{path}.<key>",
                line_number=line_number,
                pmid=pmid,
                events=events,
                counts=counts,
            )
            if normalized_key in normalized:
                raise ValueError(
                    f"Key collision after encoding normalization at {path}: "
                    f"{normalized_key!r}"
                )
            child_path = f"{path}.{normalized_key}"
            normalized[normalized_key] = _normalize_value(
                item,
                path=child_path,
                line_number=line_number,
                pmid=pmid,
                events=events,
                counts=counts,
            )
        return normalized

    return value


def normalize_record(
    raw_line: bytes,
    *,
    line_number: int = 1,
    counts: Counter[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Decode and normalize one PubMed JSONL record.

    Valid UTF-8 is preserved. Invalid bytes are first captured with
    surrogateescape, then mapped through CP1252 where defined. Undefined
    CP1252 bytes are preserved as C1 control code points and explicitly
    reported; this does not claim to recover their intended glyphs.
    """
    if counts is None:
        counts = Counter()

    decoded = raw_line.decode("utf-8", errors="surrogateescape")
    record = json.loads(decoded, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(record, dict):
        raise ValueError("JSON root must be an object")

    for field in ("pmid", "title", "abstract"):
        if field not in record:
            raise ValueError(f"Missing required field: {field}")

    pmid_value = record.get("pmid")
    pmid = str(pmid_value) if pmid_value is not None else None
    events: list[dict[str, Any]] = []
    normalized = _normalize_value(
        record,
        path="$",
        line_number=line_number,
        pmid=pmid,
        events=events,
        counts=counts,
    )
    if not isinstance(normalized, dict):
        raise ValueError("Normalized JSON root must be an object")

    # Strict UTF-8 encoding also proves no surrogateescaped bytes remain.
    serialized = json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    serialized.encode("utf-8", errors="strict")
    # Verify the exact serialized representation remains valid JSON.
    json.loads(serialized, object_pairs_hook=_reject_duplicate_keys)
    return normalized, events


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(fd)
    return Path(name)


def normalize_file(
    input_path: Path,
    output_path: Path,
    audit_path: Path,
    *,
    strict_undefined: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    audit_path = audit_path.expanduser().resolve()

    if len({input_path, output_path, audit_path}) != 3:
        raise ValueError("Input, output, and audit paths must all be different")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if not overwrite and (output_path.exists() or audit_path.exists()):
        raise FileExistsError(
            "Output or audit file already exists; choose new paths or pass --overwrite"
        )

    output_tmp = _temporary_path(output_path)
    audit_tmp = _temporary_path(audit_path)
    counts: Counter[str] = Counter()
    events: list[dict[str, Any]] = []
    total_lines = 0
    output_digest = hashlib.sha256()

    try:
        with input_path.open("rb") as source, output_tmp.open("wb") as target:
            for line_number, raw_line in enumerate(source, start=1):
                total_lines += 1
                try:
                    record, line_events = normalize_record(
                        raw_line,
                        line_number=line_number,
                        counts=counts,
                    )
                except Exception as exc:
                    raise ValueError(
                        f"Failed to normalize line {line_number}: {exc}"
                    ) from exc

                events.extend(line_events)
                serialized = json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8", errors="strict")
                output_line = serialized + b"\n"
                target.write(output_line)
                output_digest.update(output_line)
            target.flush()
            os.fsync(target.fileno())

        if strict_undefined and counts["undefined_bytes_preserved"]:
            raise ValueError(
                "Strict mode rejected undefined CP1252 bytes: "
                f"{counts['undefined_bytes_preserved']} occurrence(s). "
                "No output was committed."
            )

        audit = {
            "tool": "normalize_pubmed_encoding",
            "version": 1,
            "policy": {
                "valid_utf8": "preserved",
                "invalid_utf8_bytes": (
                    "map through CP1252 where defined; preserve undefined "
                    "CP1252 bytes as corresponding Unicode C1 code points"
                ),
                "undefined_byte_note": (
                    "C1 preservation retains the byte value but does not "
                    "recover or assert the intended original character."
                ),
                "source_mutated": False,
            },
            "source": str(input_path),
            "output": str(output_path),
            "total_records": total_lines,
            "normalized_records": total_lines,
            "records_with_encoding_repairs": len(
                {event["line"] for event in events}
            ),
            "repair_event_count": len(events),
            "counts": dict(sorted(counts.items())),
            "source_sha256": _sha256_file(input_path),
            "output_sha256": output_digest.hexdigest(),
            "repair_events": events,
        }

        audit_bytes = (
            json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8", errors="strict")
        with audit_tmp.open("wb") as handle:
            handle.write(audit_bytes)
            handle.flush()
            os.fsync(handle.fileno())

        # Both files are fully prepared before either destination is replaced.
        os.replace(output_tmp, output_path)
        os.replace(audit_tmp, audit_path)
        return audit
    except Exception:
        output_tmp.unlink(missing_ok=True)
        audit_tmp.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize mixed-encoding PubMed JSONL into strict UTF-8 JSONL "
            "and write a per-byte repair audit. The source is never modified."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Source PubMed JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Normalized UTF-8 JSONL.")
    parser.add_argument("--audit-output", type=Path, required=True, help="JSON repair audit.")
    parser.add_argument(
        "--strict-undefined",
        action="store_true",
        help="Abort without committing outputs if any CP1252-undefined byte is found.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing output and audit files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        audit = normalize_file(
            args.input,
            args.output,
            args.audit_output,
            strict_undefined=args.strict_undefined,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "result": "PASS",
                "total_records": audit["total_records"],
                "records_with_encoding_repairs": audit[
                    "records_with_encoding_repairs"
                ],
                "repair_event_count": audit["repair_event_count"],
                "counts": audit["counts"],
                "output": audit["output"],
                "audit": str(args.audit_output.resolve()),
                "source_sha256": audit["source_sha256"],
                "output_sha256": audit["output_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
