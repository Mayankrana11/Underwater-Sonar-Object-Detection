"""Parser for official UATD XML annotations.

UATD XML files follow a custom VOC-like structure:
    <annotation>
        <sonar>
            <range>10.0014</range>
            <azimuth>120</azimuth>
            <elevation>12</elevation>
            <soundspeed>1466.2</soundspeed>
            <frequency>1200k</frequency>
        </sonar>
        <file>
            <folder>UATD_Training</folder>
            <filename>00001</filename>
        </file>
        <size>
            <width>1024</width>
            <height>1028</height>
            <channel>3</channel>
        </size>
        <object>
            <name>human body</name>
            <bndbox>
                <xmin>726</xmin>
                <ymin>429</ymin>
                <xmax>776</xmax>
                <ymax>500</ymax>
            </bndbox>
        </object>
    </annotation>
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class SonarMetadata:
    """Acoustic sensor metadata embedded in UATD XML annotations."""

    range_m: Optional[float] = None
    azimuth: Optional[float] = None
    elevation: Optional[float] = None
    soundspeed: Optional[float] = None
    frequency: Optional[str] = None


@dataclass
class UATDObject:
    """Single annotated object instance from a UATD XML file."""

    object_index: int
    raw_name: str
    name: str
    xmin: Optional[float]
    ymin: Optional[float]
    xmax: Optional[float]
    ymax: Optional[float]
    parse_errors: List[str] = field(default_factory=list)

    @property
    def has_numeric_box(self) -> bool:
        vals = (self.xmin, self.ymin, self.xmax, self.ymax)
        return all(v is not None and math.isfinite(v) for v in vals)


@dataclass
class UATDAnnotation:
    """Parsed contents of a single UATD XML annotation file."""

    xml_path: Path
    folder: Optional[str]
    filename: Optional[str]
    width: Optional[int]
    height: Optional[int]
    channels: Optional[int]
    sonar: SonarMetadata
    objects: List[UATDObject] = field(default_factory=list)
    structural_issues: List[str] = field(default_factory=list)


@dataclass
class XMLParseResult:
    """Wrapper returning either a parsed annotation or explicit parse failure details."""

    xml_path: Path
    annotation: Optional[UATDAnnotation] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.annotation is not None and self.error is None


def _get_text(parent: Optional[ET.Element], tag: str) -> Optional[str]:
    if parent is None:
        return None
    elem = parent.find(tag)
    if elem is None or elem.text is None:
        return None
    return elem.text.strip()


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except ValueError:
        return None


def _parse_int(value: Optional[str]) -> Optional[int]:
    parsed = _parse_float(value)
    if parsed is None:
        return None
    return int(round(parsed))


def parse_uatd_xml(xml_path: Path | str) -> XMLParseResult:
    """Parse a UATD XML annotation file without silently discarding anomalies.

    Handles both UATD's `<file>/<filename>` & `<size>/<channel>` schema and
    standard Pascal VOC fallback tags (`<filename>`, `<size>/<depth>`).
    """
    path = Path(xml_path)
    if not path.exists():
        return XMLParseResult(xml_path=path, error=f"XML file does not exist: {path}")
    if path.stat().st_size == 0:
        return XMLParseResult(xml_path=path, error="XML file is empty (0 bytes)")

    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError as exc:
        return XMLParseResult(xml_path=path, error=f"Malformed XML: {exc}")
    except Exception as exc:  # pragma: no cover - defensive fallback
        return XMLParseResult(xml_path=path, error=f"Failed reading XML: {exc}")

    if root is None or root.tag != "annotation":
        return XMLParseResult(
            xml_path=path,
            error=f"Unexpected root XML tag: '{root.tag if root is not None else None}' (expected 'annotation')",
        )

    structural_issues: List[str] = []

    # Sonar metadata
    sonar_elem = root.find("sonar")
    sonar = SonarMetadata(
        range_m=_parse_float(_get_text(sonar_elem, "range")),
        azimuth=_parse_float(_get_text(sonar_elem, "azimuth")),
        elevation=_parse_float(_get_text(sonar_elem, "elevation")),
        soundspeed=_parse_float(_get_text(sonar_elem, "soundspeed")),
        frequency=_get_text(sonar_elem, "frequency"),
    )

    # File metadata (UATD uses <file><folder>...</folder><filename>...</filename></file>)
    file_elem = root.find("file")
    folder = _get_text(file_elem, "folder") or _get_text(root, "folder")
    filename = _get_text(file_elem, "filename") or _get_text(root, "filename")
    if not filename:
        structural_issues.append("missing_filename_tag")

    # Size metadata (UATD uses <channel>; VOC uses <depth>)
    size_elem = root.find("size")
    width = _parse_int(_get_text(size_elem, "width"))
    height = _parse_int(_get_text(size_elem, "height"))
    channels = _parse_int(_get_text(size_elem, "channel") or _get_text(size_elem, "depth"))
    if width is None or width <= 0:
        structural_issues.append("invalid_or_missing_xml_width")
    if height is None or height <= 0:
        structural_issues.append("invalid_or_missing_xml_height")

    objects: List[UATDObject] = []
    for idx, obj_elem in enumerate(root.findall("object")):
        parse_errors: List[str] = []
        raw_name_elem = obj_elem.find("name")
        raw_name = raw_name_elem.text if (raw_name_elem is not None and raw_name_elem.text is not None) else ""
        cleaned_name = " ".join(raw_name.strip().split())
        if not cleaned_name:
            parse_errors.append("missing_or_empty_class_name")

        bndbox_elem = obj_elem.find("bndbox")
        if bndbox_elem is None:
            parse_errors.append("missing_bndbox_element")
            xmin = ymin = xmax = ymax = None
        else:
            raw_xmin = _get_text(bndbox_elem, "xmin")
            raw_ymin = _get_text(bndbox_elem, "ymin")
            raw_xmax = _get_text(bndbox_elem, "xmax")
            raw_ymax = _get_text(bndbox_elem, "ymax")
            xmin = _parse_float(raw_xmin)
            ymin = _parse_float(raw_ymin)
            xmax = _parse_float(raw_xmax)
            ymax = _parse_float(raw_ymax)
            for coord_name, raw_val, parsed_val in (
                ("xmin", raw_xmin, xmin),
                ("ymin", raw_ymin, ymin),
                ("xmax", raw_xmax, xmax),
                ("ymax", raw_ymax, ymax),
            ):
                if raw_val is None or raw_val == "":
                    parse_errors.append(f"missing_{coord_name}")
                elif parsed_val is None:
                    parse_errors.append(f"non_numeric_{coord_name}:{raw_val}")

        objects.append(
            UATDObject(
                object_index=idx,
                raw_name=raw_name,
                name=cleaned_name,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
                parse_errors=parse_errors,
            )
        )

    annotation = UATDAnnotation(
        xml_path=path,
        folder=folder,
        filename=filename,
        width=width,
        height=height,
        channels=channels,
        sonar=sonar,
        objects=objects,
        structural_issues=structural_issues,
    )
    return XMLParseResult(xml_path=path, annotation=annotation)
