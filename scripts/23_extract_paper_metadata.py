from __future__ import annotations

import csv
import re
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def decode_pdf_literal(value: str) -> str:
    value = value.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    return re.sub(r"\\([0-7]{1,3})", lambda m: chr(int(m.group(1), 8)), value)


def extract_pdf_metadata(data: bytes) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for key in ["Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate"]:
        match = re.search(rb"/" + key.encode() + rb"\s*\((.*?)\)", data, re.S)
        if match:
            metadata[key] = decode_pdf_literal(match.group(1).decode("latin1", "ignore")).strip()
    return metadata


def extract_stream_text(data: bytes, max_strings: int = 250) -> str:
    strings: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        chunk = match.group(1)
        try:
            decoded = zlib.decompress(chunk)
        except Exception:
            continue
        text = decoded.decode("latin1", "ignore")
        values = re.findall(r"\((?:\\.|[^\\)]){2,}\)", text)
        for value in values:
            clean = decode_pdf_literal(value[1:-1])
            clean = re.sub(r"\s+", " ", clean).strip()
            if len(clean) >= 3:
                strings.append(clean)
            if len(strings) >= max_strings:
                return " | ".join(strings)
    return " | ".join(strings)


def extract_doi(text: str) -> str:
    match = re.search(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, re.I)
    if not match:
        return ""
    return match.group(0).rstrip(".>,)]}")


def extract_abstract_candidate(text: str) -> str:
    compact = re.sub(r"\s+", " ", text.replace(" | ", " ")).strip()
    match = re.search(r"\bAbstract[:\s]+(.{120,1800}?)(?:\bKeywords\b|\bIntroduction\b|\b1\.?\s+Introduction\b|$)", compact, re.I)
    if not match:
        return ""
    return match.group(1).strip()


def main() -> None:
    out_path = ROOT / "docs" / "paper_metadata_raw.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for pdf in sorted((ROOT / "papers").glob("*.pdf")):
        data = pdf.read_bytes()
        metadata = extract_pdf_metadata(data)
        text = extract_stream_text(data)
        combined = " ".join([metadata.get("Title", ""), metadata.get("Author", ""), metadata.get("Subject", ""), text])
        rows.append(
            {
                "pdf_filename": pdf.name,
                "metadata_title": metadata.get("Title", ""),
                "metadata_author": metadata.get("Author", ""),
                "metadata_subject": metadata.get("Subject", ""),
                "metadata_keywords": metadata.get("Keywords", ""),
                "creation_date": metadata.get("CreationDate", ""),
                "doi_candidate": extract_doi(combined),
                "abstract_candidate": extract_abstract_candidate(text),
                "text_preview": text[:4000],
            }
        )
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_ALL, escapechar="\\")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
