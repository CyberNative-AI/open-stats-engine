"""The small SpreadsheetML writer used for appendix tables."""

import re
from itertools import groupby
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from .errors import Unsupported
from .missing import SYSMISS

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006"
XML = "http://www.w3.org/XML/1998/namespace"
MAX_ROW, MAX_COL = 1_048_576, 16_384

STYLES = f"""<styleSheet xmlns="{MAIN}">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><name val="Calibri"/></font>
  </fonts>
  <fills count="2"><fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill></fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


def xml_text(value):
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", value):
        raise Unsupported("Excel text contains characters outside XML 1.0")
    # A literal SpreadsheetML escape sequence needs an escaped leading underscore.
    return re.sub(r"_(?=x[0-9A-Fa-f]{4}_)", "_x005F_", value)


def _column_name(number):
    name = ""
    while number:
        number, digit = divmod(number - 1, 26)
        name = chr(65 + digit) + name
    return name


def _sheet(cells):
    root = ET.Element("worksheet", xmlns=MAIN)
    data = ET.SubElement(root, "sheetData")
    for row_index, entries in groupby(sorted(cells), key=lambda address: address[0]):
        row = ET.SubElement(data, "row", r=str(row_index))
        for address in entries:
            value, bold = cells[address]
            cell = ET.SubElement(row, "c", r=f"{_column_name(address[1])}{row_index}")
            if bold:
                cell.set("s", "1")
            if isinstance(value, str):
                if len(value.encode("utf-16-le", errors="surrogatepass")) > 65_534:
                    raise Unsupported("Excel text exceeds the cell limit")
                cell.set("t", "inlineStr")
                contents = ET.SubElement(cell, "is")
                text = ET.SubElement(contents, "t", {f"{{{XML}}}space": "preserve"})
                text.text = xml_text(value)
            elif value < SYSMISS:
                ET.SubElement(cell, "v").text = repr(float(value))
    return root


def _relationship(root, number, kind, target):
    ET.SubElement(root, "Relationship", Id=f"rId{number}", Type=f"{OFFICE_REL}/{kind}", Target=target)


def _xml(archive, name, node):
    data = ET.tostring(node, encoding="utf-8", xml_declaration=True)
    archive.writestr(name, data.replace(b"\r", b"&#13;"))


def write(stream, sheets):
    """Write a complete workbook to an already open binary stream."""
    types = ET.Element("Types", xmlns=f"{PACKAGE}/content-types")
    ET.SubElement(types, "Default", Extension="rels", ContentType=f"{PACKAGE}/relationships+xml")
    ET.SubElement(types, "Default", Extension="xml", ContentType="application/xml")
    package_rels = ET.Element("Relationships", xmlns=f"{PACKAGE}/relationships")
    _relationship(package_rels, 1, "officeDocument", "xl/workbook.xml")
    workbook = ET.Element("workbook", {"xmlns": MAIN, "xmlns:r": OFFICE_REL})
    sheet_list = ET.SubElement(workbook, "sheets")
    workbook_rels = ET.Element("Relationships", xmlns=f"{PACKAGE}/relationships")
    part_types = [
        ("xl/workbook.xml", "spreadsheetml.sheet.main"),
        ("xl/styles.xml", "spreadsheetml.styles"),
    ]

    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        for index, (name, cells) in enumerate(sheets.items(), 1):
            part = f"worksheets/sheet{index}.xml"
            ET.SubElement(sheet_list, "sheet", name=xml_text(name), sheetId=str(index), attrib={"r:id": f"rId{index}"})
            _relationship(workbook_rels, index, "worksheet", part)
            part_types.append((f"xl/{part}", "spreadsheetml.worksheet"))
            _xml(archive, f"xl/{part}", _sheet(cells))
        _relationship(workbook_rels, len(sheets) + 1, "styles", "styles.xml")
        for part, kind in part_types:
            ET.SubElement(types, "Override", PartName=f"/{part}",
                          ContentType=f"application/vnd.openxmlformats-officedocument.{kind}+xml")
        _xml(archive, "[Content_Types].xml", types)
        _xml(archive, "_rels/.rels", package_rels)
        _xml(archive, "xl/workbook.xml", workbook)
        _xml(archive, "xl/_rels/workbook.xml.rels", workbook_rels)
        archive.writestr("xl/styles.xml", STYLES)
