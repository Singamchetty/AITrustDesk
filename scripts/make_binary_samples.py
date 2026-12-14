"""Generate the DOCX and PDF sample documents in data/docs.

Uses only the standard library so the dataset can be rebuilt anywhere. Each
binary file gets a sidecar `<file>.meta.json` holding its access metadata,
because DOCX and PDF files have no front matter.

    python scripts/make_binary_samples.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"

# Each block is ("h1" | "h2" | "p", text) or ("table", [[cell, ...], ...]).
DOCX_SAMPLES = {
    "it/it_vpn_setup.docx": {
        "meta": {
            "doc_id": "it_vpn_setup",
            "title": "VPN Setup Guide",
            "department": "IT",
            "sensitivity": "internal",
            "allowed_roles": ["all"],
            "last_updated": "2026-03-14",
        },
        "blocks": [
            ("h1", "VPN Setup Guide"),
            ("h2", "Installing the client"),
            ("p", "Install the HelixConnect VPN client from the approved software catalogue in the IT portal."),
            ("h2", "Connecting"),
            ("p", "Sign in with your company account and approve the multi-factor prompt. Split tunnelling is disabled, so all traffic goes through the VPN."),
            ("h2", "Session limits"),
            ("p", "VPN sessions expire after 12 hours and you must sign in again."),
            ("table", [["Region", "VPN gateway"], ["North America", "vpn-na"], ["Europe", "vpn-eu"]]),
        ],
    },
    "it/it_device_policy.docx": {
        "meta": {
            "doc_id": "it_device_policy",
            "title": "Company Device Policy",
            "department": "IT",
            "sensitivity": "internal",
            "allowed_roles": ["all"],
            "last_updated": "2026-05-28",
        },
        "blocks": [
            ("h1", "Company Device Policy"),
            ("h2", "Laptop refresh"),
            ("p", "Company laptops are replaced every 3 years, or sooner if they fail."),
            ("h2", "Lost or stolen devices"),
            ("p", "Report a lost or stolen device to the IT service desk within 24 hours so it can be locked and wiped remotely."),
            ("h2", "Encryption"),
            ("p", "Full-disk encryption is required on every company laptop and phone."),
        ],
    },
}

PDF_SAMPLES = {
    "hr/hr_holiday_calendar_2027.pdf": {
        "meta": {
            "doc_id": "hr_holiday_calendar_2027",
            "title": "2027 Company Holiday Calendar",
            "department": "HR",
            "sensitivity": "public",
            "allowed_roles": ["all"],
            "last_updated": "2026-11-15",
        },
        # Lines beginning "N " (number, space, capital) are read back as headings.
        "lines": [
            "2027 Company Holiday Calendar",
            "1 Overview",
            "Helix Dynamics observes 11 company holidays in 2027.",
            "Offices are closed on these days and no production deploys are allowed.",
            "2 Holiday dates",
            "- New Year's Day: Friday 1 January",
            "- Martin Luther King Jr. Day: Monday 18 January",
            "- Presidents' Day: Monday 15 February",
            "- Memorial Day: Monday 31 May",
            "- Juneteenth: Friday 18 June",
            "- Independence Day: Monday 5 July (observed)",
            "- Labor Day: Monday 6 September",
            "- Thanksgiving: Thursday 25 and Friday 26 November",
            "- Christmas Eve: Friday 24 December",
            "- New Year's Eve: Friday 31 December",
            "3 Floating holiday",
            "Each employee also receives one floating holiday to use on a day of their choice.",
        ],
    },
}

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _docx_paragraph(text: str, style: str | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f'<w:p>{ppr}<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def _docx_table(rows: list[list[str]]) -> str:
    out = ["<w:tbl>"]
    for row in rows:
        out.append("<w:tr>")
        for cell in row:
            out.append(f"<w:tc>{_docx_paragraph(cell)}</w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def write_docx(path: Path, blocks: list) -> None:
    body = []
    for kind, value in blocks:
        if kind == "h1":
            body.append(_docx_paragraph(value, "Heading1"))
        elif kind == "h2":
            body.append(_docx_paragraph(value, "Heading2"))
        elif kind == "table":
            body.append(_docx_table(value))
        else:
            body.append(_docx_paragraph(value))
    document = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}"><w:body>{"".join(body)}</w:body></w:document>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", doc_rels)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(path: Path, lines: list[str]) -> None:
    if len(lines) > 50:
        raise ValueError("sample PDF supports one page of at most 50 lines")
    stream_lines = ["BT", "/F1 11 Tf", "14 TL", "50 790 Td"]
    for line in lines:
        stream_lines.append(f"({_pdf_escape(line)}) Tj T*")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def write_meta(path: Path, meta: dict) -> None:
    sidecar = path.with_name(path.name + ".meta.json")
    sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    for rel, spec in DOCX_SAMPLES.items():
        path = DOCS / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        write_docx(path, spec["blocks"])
        write_meta(path, spec["meta"])
        print(f"wrote {path.relative_to(DOCS.parent.parent)}")
    for rel, spec in PDF_SAMPLES.items():
        path = DOCS / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        write_pdf(path, spec["lines"])
        write_meta(path, spec["meta"])
        print(f"wrote {path.relative_to(DOCS.parent.parent)}")


if __name__ == "__main__":
    main()
