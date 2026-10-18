r"""A small Excel (.xlsx) writer.

The console's reports are opened in Excel, and a CSV cannot carry any of the things that
make a sheet readable: a heading that spans the table, a header row that stays put while
you scroll, column widths that fit their content, filters on the first row. Those are all
properties of the file rather than the text inside it, so the export has to be a real
workbook.

An ``.xlsx`` is a zip of XML parts. Only six are needed, and they are written here by hand
so the kiosk keeps working on a laptop with no internet and no extra packages - the same
reason the release ships compiled bytecode instead of pulling a library at runtime.
"""

from __future__ import annotations

import re
import zipfile
from io import BytesIO
from typing import Any, Sequence

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

# Characters an XML document may not contain at all; a stray one makes Excel offer to
# repair the file, so the value is cleaned rather than the file left broken.
INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# Anything wider than this is a paragraph, not a column: it wraps instead.
MAX_WIDTH = 52
MIN_WIDTH = 9

# Style ids used below. They are indices into <cellXfs>, so the order matters.
DEFAULT, TITLE, SUBTITLE, HEADER, TEXT, NUMBER, TEXT_BAND, NUMBER_BAND = range(8)


def _escape(value: Any) -> str:
    text = INVALID.sub("", "" if value is None else str(value))
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace('"', "&quot;"))


def _column_name(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    name = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _as_number(value: Any) -> Any:
    """A report writes "56.4" so the CSV stays plain text; here it becomes a real number."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _cell(column: int, row: int, value: Any, style: int) -> str:
    reference = f"{_column_name(column)}{row}"
    if value is None or value == "":
        return f'<c r="{reference}" s="{style}"/>'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f'<c r="{reference}" s="{style}"><v>{value}</v></c>'
    return (f'<c r="{reference}" s="{style}" t="inlineStr">'
            f'<is><t xml:space="preserve">{_escape(value)}</t></is></c>')


STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="4">
<font><sz val="11"/><name val="Calibri"/></font>
<font><b/><sz val="14"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
<font><i/><sz val="10"/><color rgb="FF5B6770"/><name val="Calibri"/></font>
<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
</fonts>
<fills count="4">
<fill><patternFill patternType="none"/></fill>
<fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF223A5E"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFF1F4F9"/><bgColor indexed="64"/></patternFill></fill>
</fills>
<borders count="2">
<border><left/><right/><top/><bottom/><diagonal/></border>
<border><left style="thin"><color rgb="FFC9D2DE"/></left><right style="thin"><color rgb="FFC9D2DE"/></right>
<top style="thin"><color rgb="FFC9D2DE"/></top><bottom style="thin"><color rgb="FFC9D2DE"/></bottom><diagonal/></border>
</borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="8">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1">
<alignment horizontal="left" vertical="center" indent="1"/></xf>
<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1">
<alignment horizontal="left" vertical="center" indent="1"/></xf>
<xf numFmtId="0" fontId="3" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"
applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1">
<alignment horizontal="left" vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1">
<alignment horizontal="right" vertical="top"/></xf>
<xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1">
<alignment horizontal="left" vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1">
<alignment horizontal="right" vertical="top"/></xf>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>
"""


def _sheet(heading: str, subtitle: Sequence[str], columns: Sequence[str],
           rows: Sequence[Sequence[Any]], numeric: set[int]) -> str:
    """One worksheet: heading band, the lines under it, the header, then the data."""
    width = len(columns)
    last = _column_name(max(width - 1, 0))
    header_row = 2 + len(subtitle)
    final_row = header_row + len(rows)

    cells = [f'<row r="1" ht="30" customHeight="1">'
             f'{_cell(0, 1, heading, TITLE)}'
             + "".join(_cell(index, 1, None, DEFAULT) for index in range(1, width)) + "</row>"]
    for offset, line in enumerate(subtitle, start=2):
        cells.append(f'<row r="{offset}" ht="16" customHeight="1">'
                     f'{_cell(0, offset, line, SUBTITLE)}'
                     + "".join(_cell(index, offset, None, DEFAULT) for index in range(1, width))
                     + "</row>")
    cells.append(f'<row r="{header_row}" ht="30" customHeight="1">'
                 + "".join(_cell(index, header_row, name, HEADER)
                           for index, name in enumerate(columns)) + "</row>")
    for position, row in enumerate(rows):
        number = header_row + 1 + position
        band = TEXT_BAND if position % 2 else TEXT
        number_band = NUMBER_BAND if position % 2 else NUMBER
        padded = list(row) + [None] * (width - len(row))
        cells.append(f'<row r="{number}">' + "".join(
            _cell(index, number, _as_number(value) if index in numeric else value,
                  number_band if index in numeric else band)
            for index, value in enumerate(padded[:width])) + "</row>")

    # Widths follow the header and the widest value, with the text of a paragraph column
    # capped so it wraps inside the sheet instead of running off the screen.
    widths = []
    for index, name in enumerate(columns):
        longest = max([len(str(name))] + [len(str(row[index])) for row in rows
                                          if index < len(row) and row[index] is not None])
        size = min(max(longest + 2, MIN_WIDTH), MAX_WIDTH)
        widths.append(f'<col min="{index + 1}" max="{index + 1}" width="{size}" customWidth="1"/>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="A1:{last}{final_row}"/>'
        '<sheetViews><sheetView showGridLines="0" tabSelected="1" '
        'workbookViewId="0">'
        f'<pane ySplit="{header_row}" topLeftCell="A{header_row + 1}" '
        'activePane="bottomLeft" state="frozen"/>'
        '</sheetView></sheetViews>'
        '<sheetFormatPr defaultRowHeight="15"/>'
        f'<cols>{"".join(widths)}</cols>'
        f'<sheetData>{"".join(cells)}</sheetData>'
        f'<autoFilter ref="A{header_row}:{last}{final_row}"/>'
        f'<mergeCells count="{1 + len(subtitle)}">'
        f'<mergeCell ref="A1:{last}1"/>'
        + "".join(f'<mergeCell ref="A{offset}:{last}{offset}"/>'
                  for offset in range(2, 2 + len(subtitle)))
        + '</mergeCells>'
        '<printOptions horizontalCentered="1"/>'
        '<pageMargins left="0.4" right="0.4" top="0.6" bottom="0.6" header="0.3" footer="0.3"/>'
        '<pageSetup paperSize="9" orientation="landscape" fitToWidth="1" fitToHeight="0"/>'
        '</worksheet>')


def _workbook(sheet_title: str, header_row: int) -> str:
    """The header row is repeated at the top of every printed page."""
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets>'
            f'<sheet name="{_escape(sheet_title[:31])}" sheetId="1" r:id="rId1"/>'
            '</sheets>'
            '<definedNames><definedName name="_xlnm.Print_Titles" localSheetId="0">'
            f"'{_escape(sheet_title[:31])}'!$1:${header_row}"
            '</definedName></definedNames>'
            '</workbook>')


def build(title: str, subtitle: Sequence[str], columns: Sequence[str],
          rows: Sequence[Sequence[Any]], *, sheet_title: str,
          numeric: Sequence[str] = ()) -> bytes:
    """Assemble the workbook: a heading band, the notes under it, then the table."""
    numeric_index = {columns.index(name) for name in numeric if name in columns}
    header_row = 2 + len(subtitle)
    sheet = _sheet(title, subtitle, columns, rows, numeric_index)
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("[Content_Types].xml",
                        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                        '<Default Extension="rels" ContentType='
                        '"application/vnd.openxmlformats-package.relationships+xml"/>'
                        '<Default Extension="xml" ContentType="application/xml"/>'
                        '<Override PartName="/xl/workbook.xml" ContentType='
                        '"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType='
                        '"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                        '<Override PartName="/xl/styles.xml" ContentType='
                        '"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                        '</Types>')
        bundle.writestr("_rels/.rels",
                        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                        '<Relationship Id="rId1" Type='
                        '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                        'Target="xl/workbook.xml"/></Relationships>')
        bundle.writestr("xl/_rels/workbook.xml.rels",
                        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                        '<Relationship Id="rId1" Type='
                        '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                        'Target="worksheets/sheet1.xml"/>'
                        '<Relationship Id="rId2" Type='
                        '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
                        'Target="styles.xml"/></Relationships>')
        bundle.writestr("xl/workbook.xml", _workbook(sheet_title, header_row))
        bundle.writestr("xl/styles.xml", STYLES)
        bundle.writestr("xl/worksheets/sheet1.xml", sheet)
    return archive.getvalue()
