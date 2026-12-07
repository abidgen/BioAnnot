"""Minimal read-only .xlsx reader (standard library only).

An .xlsx workbook is a zip of XML parts. This reads one worksheet's cell values
as strings — shared strings, inline strings and plain values — which is all the
Cell Surface Protein Atlas tables (src/fetchers/surface.py) need. No formulas,
dates or styles are interpreted. Kept local so a single static dataset does not
add a spreadsheet dependency. Deliberately narrow: anything outside that subset
raises :class:`XLSXFormatError` rather than being guessed at.
"""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

_M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_COL = re.compile(r"[A-Z]+(?=\d)")


class XLSXFormatError(ValueError):
    """The workbook uses a structure this reader does not handle."""


def _col_index(ref: str | None) -> int:
    m = _COL.match(ref or "")
    if not m:
        raise XLSXFormatError(f"cell without a usable reference: {ref!r}")
    n = 0
    for ch in m.group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def _shared_strings(z: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    return ["".join(t.text or "" for t in si.iter(f"{_M}t")) for si in root.findall(f"{_M}si")]


def _sheet_part(z: zipfile.ZipFile, name: str) -> str:
    workbook = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    for sheet in workbook.find(f"{_M}sheets"):
        if sheet.get("name") == name:
            path = target[sheet.get(f"{_R}id")].lstrip("/")
            return path if path.startswith("xl/") else f"xl/{path}"
    raise XLSXFormatError(f"no worksheet named {name!r}")


def read_sheet(path: str | Path, name: str) -> Iterator[list[str]]:
    """Rows of worksheet ``name`` as lists of strings (missing cells are "")."""
    with zipfile.ZipFile(path) as z:
        strings = _shared_strings(z)
        root = ET.fromstring(z.read(_sheet_part(z, name)))
    for row in root.iter(f"{_M}row"):
        cells: dict[int, str] = {}
        for c in row.findall(f"{_M}c"):
            kind = c.get("t")
            if kind == "inlineStr":
                value = "".join(t.text or "" for t in c.iter(f"{_M}t"))
            else:
                v = c.find(f"{_M}v")
                if v is None:
                    continue
                if kind == "s":
                    try:
                        value = strings[int(v.text)]
                    except (ValueError, IndexError, TypeError) as exc:
                        raise XLSXFormatError(f"bad shared-string index {v.text!r}") from exc
                elif kind in (None, "n", "str"):
                    value = v.text or ""
                else:  # b(oolean), e(rror), d(ate): not used by the pinned tables
                    raise XLSXFormatError(f"unsupported cell type {kind!r} at {c.get('r')}")
            cells[_col_index(c.get("r"))] = value
        yield [cells.get(i, "") for i in range(max(cells) + 1)] if cells else []
