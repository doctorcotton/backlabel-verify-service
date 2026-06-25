from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from backlabel_verify_service.domain.models import BoundingBox, RecognizedTextLine


class NutritionColumnRole(StrEnum):
    LABEL = "label"
    VALUE = "value"
    NRV = "nrv"
    TABLE = "table"


_SHELF_LIFE_MARKERS = (
    "保质期",
    "贮存条件",
    "请置于阴凉",
    "开盖后请及时",
    "生产日期",
    "具体生产单位",
)
_NUTRITION_TABLE_MARKERS = (
    "项目",
    "NRV",
    "能量",
    "蛋白质",
    "脂肪",
    "碳水化合物",
    "每100",
)
_NUTRITION_TABLE_ANCHOR_PATTERN = re.compile(
    r"NRV|每100|项目|能量|蛋白质|脂肪|碳水化合物|饱和脂肪",
    re.IGNORECASE,
)
_VALUE_COLUMN_PATTERN = re.compile(r"[\d.]+\s*(?:g|mg|kJ)\b", re.IGNORECASE)
_NRV_COLUMN_PATTERN = re.compile(r"^\s*\d+\s*%\s*$")
_LABEL_COLUMN_PATTERN = re.compile(
    r"(?:——糖|糖|钠|锌|维生素|烟酸|烟酰胺|能量|蛋白质|脂肪|碳水化合物|饱和脂肪)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ColumnCluster:
    center_x: float
    lines: tuple[RecognizedTextLine, ...]


def infer_nutrition_column_role(field_key: str) -> NutritionColumnRole | None:
    if field_key == "nutrition_main_table":
        return NutritionColumnRole.TABLE
    if field_key.endswith("_label_column") or field_key == "nutrition_label_column":
        return NutritionColumnRole.LABEL
    if field_key.endswith("_value_column") or field_key == "nutrition_value_column":
        return NutritionColumnRole.VALUE
    if field_key.endswith("_nrv") or field_key == "nutrition_nrv":
        return NutritionColumnRole.NRV
    return None


def cluster_lines_by_x_axis(
    recognized_lines: list[RecognizedTextLine],
    *,
    min_column_gap_px: float | None = None,
) -> list[ColumnCluster]:
    if not recognized_lines:
        return []

    resolved_gap = min_column_gap_px or _infer_min_column_gap_px(recognized_lines)
    ordered_lines = sorted(recognized_lines, key=line_center_x)
    clusters: list[list[RecognizedTextLine]] = [[ordered_lines[0]]]
    for line in ordered_lines[1:]:
        current_cluster = clusters[-1]
        cluster_center = sum(line_center_x(item) for item in current_cluster) / len(current_cluster)
        if line_center_x(line) - cluster_center > resolved_gap:
            clusters.append([line])
            continue
        current_cluster.append(line)

    return [
        ColumnCluster(
            center_x=sum(line_center_x(item) for item in cluster) / len(cluster),
            lines=tuple(sorted(cluster, key=lambda item: item.bounding_box.top)),
        )
        for cluster in clusters
    ]


def filter_lines_for_nutrition_field(
    *,
    field_key: str,
    recognized_lines: list[RecognizedTextLine],
) -> list[RecognizedTextLine]:
    role = infer_nutrition_column_role(field_key)
    if role is None or not recognized_lines:
        return recognized_lines

    table_lines = select_nutrition_table_lines(recognized_lines)
    scoped_lines = table_lines or recognized_lines

    if role == NutritionColumnRole.TABLE:
        return [
            line
            for line in scoped_lines
            if looks_like_nutrition_table_line(line.text) and not looks_like_shelf_life_line(line.text)
        ]

    content_filtered = _filter_lines_by_column_content(role=role, lines=scoped_lines)
    if content_filtered:
        return content_filtered

    return _filter_lines_by_column_position(role=role, lines=scoped_lines)


def select_nutrition_table_lines(recognized_lines: list[RecognizedTextLine]) -> list[RecognizedTextLine]:
    anchor_lines = [
        line
        for line in recognized_lines
        if _NUTRITION_TABLE_ANCHOR_PATTERN.search(line.text)
    ]
    if not anchor_lines:
        return []

    anchor_bbox = _merge_bounding_boxes([line.bounding_box for line in anchor_lines])
    vertical_padding = max(48.0, anchor_bbox.height * 2.5)
    horizontal_padding = max(72.0, anchor_bbox.width * 0.35)
    expanded_bbox = BoundingBox(
        left=anchor_bbox.left - horizontal_padding,
        top=anchor_bbox.top - vertical_padding,
        width=anchor_bbox.width + horizontal_padding * 2,
        height=anchor_bbox.height + vertical_padding * 2,
    )
    return [
        line
        for line in recognized_lines
        if _intersects(expanded_bbox, line.bounding_box)
    ]


def line_center_x(line: RecognizedTextLine) -> float:
    return line.bounding_box.left + line.bounding_box.width / 2


def column_band_for_bbox(bbox: BoundingBox, *, tolerance_ratio: float = 0.75) -> tuple[float, float]:
    center_x = bbox.left + bbox.width / 2
    half_band = max(bbox.width * tolerance_ratio, 48.0)
    return center_x - half_band, center_x + half_band


def filter_lines_within_column_band(
    *,
    anchor_bbox: BoundingBox,
    recognized_lines: list[RecognizedTextLine],
) -> list[RecognizedTextLine]:
    left_bound, right_bound = column_band_for_bbox(anchor_bbox)
    return [
        line
        for line in recognized_lines
        if left_bound <= line_center_x(line) <= right_bound
    ]


def looks_like_shelf_life_line(text: str) -> bool:
    normalized = re.sub(r"\s+", "", text)
    return any(marker.replace(" ", "") in normalized for marker in _SHELF_LIFE_MARKERS)


def looks_like_nutrition_table_line(text: str) -> bool:
    normalized = re.sub(r"\s+", "", text)
    if looks_like_shelf_life_line(text):
        return False
    if re.search(r"\d+\s*%", text):
        return True
    return any(marker.replace(" ", "") in normalized for marker in _NUTRITION_TABLE_MARKERS)


def looks_like_value_column_line(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if looks_like_shelf_life_line(text):
        return False
    if _NRV_COLUMN_PATTERN.match(text):
        return False
    return bool(_VALUE_COLUMN_PATTERN.search(compact))


def looks_like_nrv_column_line(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if looks_like_shelf_life_line(text):
        return False
    return bool(_NRV_COLUMN_PATTERN.match(text) or re.fullmatch(r"\d+%", compact))


def looks_like_label_column_line(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if looks_like_shelf_life_line(text):
        return False
    if looks_like_value_column_line(text) and not _LABEL_COLUMN_PATTERN.search(text):
        return False
    if _NRV_COLUMN_PATTERN.match(text):
        return False
    return bool(_LABEL_COLUMN_PATTERN.search(text) or compact.startswith("——"))


def _filter_lines_by_column_content(
    *,
    role: NutritionColumnRole,
    lines: list[RecognizedTextLine],
) -> list[RecognizedTextLine]:
    if role == NutritionColumnRole.VALUE:
        return [line for line in lines if looks_like_value_column_line(line.text)]
    if role == NutritionColumnRole.NRV:
        return [line for line in lines if looks_like_nrv_column_line(line.text)]
    if role == NutritionColumnRole.LABEL:
        return [line for line in lines if looks_like_label_column_line(line.text)]
    return []


def _filter_lines_by_column_position(
    *,
    role: NutritionColumnRole,
    lines: list[RecognizedTextLine],
) -> list[RecognizedTextLine]:
    clusters = cluster_lines_by_x_axis(lines)
    if not clusters:
        return lines
    if len(clusters) == 1:
        return list(clusters[0].lines)

    if role == NutritionColumnRole.LABEL:
        selected_cluster = clusters[0]
    elif role == NutritionColumnRole.VALUE:
        selected_cluster = clusters[1] if len(clusters) >= 2 else clusters[0]
    else:
        selected_cluster = clusters[-1]
    return list(selected_cluster.lines)


def _infer_min_column_gap_px(recognized_lines: list[RecognizedTextLine]) -> float:
    centers = sorted(line_center_x(line) for line in recognized_lines)
    if len(centers) < 2:
        return 36.0
    gaps = [centers[index + 1] - centers[index] for index in range(len(centers) - 1)]
    meaningful_gaps = [gap for gap in gaps if gap >= 8.0]
    if not meaningful_gaps:
        return 36.0
    smallest_gap = min(meaningful_gaps)
    return max(24.0, smallest_gap * 0.85)


def _merge_bounding_boxes(boxes: list[BoundingBox]) -> BoundingBox:
    left = min(box.left for box in boxes)
    top = min(box.top for box in boxes)
    right = max(box.left + box.width for box in boxes)
    bottom = max(box.top + box.height for box in boxes)
    return BoundingBox(
        left=left,
        top=top,
        width=right - left,
        height=bottom - top,
    )


def _intersects(outer_box: BoundingBox, inner_box: BoundingBox) -> bool:
    outer_right = outer_box.left + outer_box.width
    outer_bottom = outer_box.top + outer_box.height
    inner_right = inner_box.left + inner_box.width
    inner_bottom = inner_box.top + inner_box.height
    return not (
        inner_right < outer_box.left
        or inner_box.left > outer_right
        or inner_bottom < outer_box.top
        or inner_box.top > outer_bottom
    )
