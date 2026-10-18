"""The workbook writer, checked on the parts Excel is picky about.

A file that opens with "we found a problem with some content" is worse than no export at
all, and none of the layout a reader judges the report by - the heading band, the frozen
header, the column widths - survives a typo in the XML. These read the package back.
"""

from __future__ import annotations

import io
import zipfile
import xml.etree.ElementTree as ET

from app import spreadsheet

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
COLUMNS = ("Date", "Student ID", "Full name", "Match confidence (%)")
ROWS = [["2026-10-18", "244S042", "Ameer Hamza Arshad", "50.8"],
        ["2026-10-17", "007", "M. MUSAB", "56.4"]]
SUBTITLE = ("Generated 2026-10-18 11:14:39 local time from the attendance.db database",
            "Records: 2",
            "One row per student per day.")


def workbook(rows=ROWS, columns=COLUMNS, numeric=("Match confidence (%)",)) -> zipfile.ZipFile:
    payload = spreadsheet.build("MTRAUMS 2.1 - Attendance register", SUBTITLE, columns, rows,
                                sheet_title="Attendance register", numeric=numeric)
    return zipfile.ZipFile(io.BytesIO(payload))


def sheet(workbook_: zipfile.ZipFile) -> ET.Element:
    return ET.fromstring(workbook_.read("xl/worksheets/sheet1.xml"))


def cell_text(cell: ET.Element) -> str:
    inline = cell.find(f"{NS}is/{NS}t")
    return inline.text if inline is not None else (cell.findtext(f"{NS}v") or "")


def row_values(root: ET.Element, number: int) -> list[str]:
    row = next(item for item in root.iter(f"{NS}row") if item.get("r") == str(number))
    return [cell_text(cell) for cell in row.findall(f"{NS}c")]


def test_the_package_holds_the_parts_excel_opens():
    names = set(workbook().namelist())
    assert {"[Content_Types].xml", "_rels/.rels", "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels", "xl/styles.xml",
            "xl/worksheets/sheet1.xml"} <= names


def test_every_part_is_well_formed():
    for name in workbook().namelist():
        ET.fromstring(workbook().read(name))


def test_the_heading_and_the_notes_sit_above_the_table():
    root = sheet(workbook())
    # The merged rows still carry their empty filler cells, so only the first is read.
    assert row_values(root, 1)[0] == "MTRAUMS 2.1 - Attendance register"
    assert row_values(root, 2)[0] == SUBTITLE[0]
    assert row_values(root, 2 + len(SUBTITLE)) == list(COLUMNS)


def test_the_data_arrives_in_order():
    root = sheet(workbook())
    header = 2 + len(SUBTITLE)
    assert row_values(root, header + 1)[:3] == ["2026-10-18", "244S042", "Ameer Hamza Arshad"]
    assert row_values(root, header + 2)[:2] == ["2026-10-17", "007"]


def test_a_percentage_is_a_number_and_an_id_keeps_its_leading_zero():
    root = sheet(workbook())
    cells = {cell.get("r"): cell for cell in root.iter(f"{NS}c")}
    confidence = cells["D7"]
    assert confidence.get("t") is None
    assert confidence.findtext(f"{NS}v") == "56.4"
    student_id = cells["B7"]
    assert student_id.get("t") == "inlineStr"
    assert cell_text(student_id) == "007"


def test_the_header_row_stays_put_and_carries_the_filter():
    root = sheet(workbook())
    header = 2 + len(SUBTITLE)
    pane = root.find(f".//{NS}pane")
    assert pane.get("state") == "frozen"
    assert int(pane.get("ySplit")) == header
    assert root.find(f"{NS}autoFilter").get("ref") == f"A{header}:D{header + len(ROWS)}"


def test_columns_are_wide_enough_for_what_they_hold_and_capped_for_paragraphs():
    root = sheet(workbook())
    widths = [int(column.get("width")) for column in root.iter(f"{NS}col")]
    assert len(widths) == len(COLUMNS)
    assert widths[0] > len("2026-10-18")
    long_text = ["x" * 400]
    root = sheet(workbook(rows=[long_text + ["", "", ""]], columns=("Why",) + COLUMNS[:3],
                          numeric=()))
    assert max(int(column.get("width")) for column in root.iter(f"{NS}col")) <= spreadsheet.MAX_WIDTH


def test_a_control_character_cannot_break_the_file():
    broken = [["2026-10-18", "244\x07S042", "Ameer\x00 Hamza", "50.8"]]
    root = sheet(workbook(rows=broken))
    assert row_values(root, 2 + len(SUBTITLE) + 1)[2] == "Ameer Hamza"


def test_the_styles_a_reader_sees_are_all_defined():
    styles = ET.fromstring(workbook().read("xl/styles.xml"))
    declared = int(styles.find(f"{NS}cellXfs").get("count"))
    assert declared == len(styles.find(f"{NS}cellXfs").findall(f"{NS}xf"))
    used = {int(cell.get("s")) for cell in sheet(workbook()).iter(f"{NS}c")}
    assert max(used) < declared
