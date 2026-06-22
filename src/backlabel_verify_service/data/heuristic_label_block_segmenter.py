from __future__ import annotations

from backlabel_verify_service.application.models import DocumentConsensusBlock
from backlabel_verify_service.domain.models import BoundingBox, RecognizedTextLine


class HeuristicLabelBlockSegmenter:
    # 首版先用 OCR 行聚类做 PNG 背标切块，后续再替换更强版面分析。
    def __init__(self, *, row_gap_ratio: float = 1.4, x_overlap_ratio: float = 0.2) -> None:
        self._row_gap_ratio = row_gap_ratio
        self._x_overlap_ratio = x_overlap_ratio

    async def segment(
        self,
        *,
        recognized_lines: list[RecognizedTextLine],
    ) -> list[DocumentConsensusBlock]:
        if not recognized_lines:
            return []
        ordered_lines = sorted(recognized_lines, key=lambda line: (line.bounding_box.top, line.bounding_box.left))
        groups: list[list[RecognizedTextLine]] = [[ordered_lines[0]]]
        for line in ordered_lines[1:]:
            current_group = groups[-1]
            previous_line = current_group[-1]
            if self._should_start_new_group(previous_line=previous_line, current_line=line):
                groups.append([line])
                continue
            current_group.append(line)

        blocks: list[DocumentConsensusBlock] = []
        for index, group in enumerate(groups, start=1):
            bbox = self._merge_bounding_boxes([line.bounding_box for line in group])
            block_type = "barcode" if self._looks_like_barcode(group, bbox) else "paragraph"
            blocks.append(
                DocumentConsensusBlock(
                    block_id=f"block_{index}",
                    block_type=block_type,
                    bounding_box=bbox,
                    seed_text="\n".join(line.text for line in group if line.text.strip()),
                    recognized_lines=list(group),
                )
            )
        return blocks

    def _should_start_new_group(
        self,
        *,
        previous_line: RecognizedTextLine,
        current_line: RecognizedTextLine,
    ) -> bool:
        previous_bottom = previous_line.bounding_box.top + previous_line.bounding_box.height
        vertical_gap = current_line.bounding_box.top - previous_bottom
        gap_threshold = max(previous_line.bounding_box.height, current_line.bounding_box.height) * self._row_gap_ratio
        overlap = self._x_overlap(previous_line.bounding_box, current_line.bounding_box)
        overlap_threshold = min(previous_line.bounding_box.width, current_line.bounding_box.width) * self._x_overlap_ratio
        if vertical_gap > gap_threshold:
            return True
        return overlap < overlap_threshold and vertical_gap > max(4.0, gap_threshold * 0.35)

    def _x_overlap(self, left: BoundingBox, right: BoundingBox) -> float:
        left_right = left.left + left.width
        right_right = right.left + right.width
        return max(0.0, min(left_right, right_right) - max(left.left, right.left))

    def _merge_bounding_boxes(self, boxes: list[BoundingBox]) -> BoundingBox:
        left = min(box.left for box in boxes)
        top = min(box.top for box in boxes)
        right = max(box.left + box.width for box in boxes)
        bottom = max(box.top + box.height for box in boxes)
        return BoundingBox(left=left, top=top, width=right - left, height=bottom - top)

    def _looks_like_barcode(self, lines: list[RecognizedTextLine], bbox: BoundingBox) -> bool:
        if bbox.height > bbox.width * 1.8:
            return True
        digits = "".join(char for line in lines for char in line.text if char.isdigit())
        compact_text = "".join(line.text.strip() for line in lines)
        return len(digits) >= 8 and len(compact_text) <= len(digits) + 4
