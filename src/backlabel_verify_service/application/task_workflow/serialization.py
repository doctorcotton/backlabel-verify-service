from __future__ import annotations

from backlabel_verify_service.application.models import ParsedDocument


def serialize_parsed_document(parsed_document: ParsedDocument) -> dict[str, object]:
    return {
        "filename": parsed_document.filename,
        "contentType": parsed_document.content_type,
        "parserName": parsed_document.parser_name,
        "pageCount": len(parsed_document.pages),
        "blockCount": len(parsed_document.blocks),
        "pages": [
            {
                "pageNumber": page.page_number,
                "width": page.width,
                "height": page.height,
                "mimeType": page.image_ref.mime_type,
            }
            for page in parsed_document.pages
        ],
        "blocks": [
            {
                "blockId": block.block_id,
                "pageNumber": block.page_number,
                "blockType": block.block_type,
                "text": block.text,
                "readingOrder": block.reading_order,
                "coordinateSpace": block.coordinate_space.value,
                "bbox": {
                    "left": block.bounding_box.left,
                    "top": block.bounding_box.top,
                    "width": block.bounding_box.width,
                    "height": block.bounding_box.height,
                },
                "confidence": {
                    "text": block.confidence.text if block.confidence is not None else None,
                    "layout": block.confidence.layout if block.confidence is not None else None,
                },
            }
            for block in parsed_document.blocks
        ],
    }


def serialize_verification_result(verification_result) -> dict[str, object]:
    payload = {
        "status": verification_result.status.value,
        "summary": {
            "checkedFieldCount": verification_result.summary.checked_field_count,
            "passCount": verification_result.summary.pass_count,
            "failCount": verification_result.summary.fail_count,
            "reviewCount": verification_result.summary.review_count,
        },
        "items": [
            {
                "fieldKey": item.field_key,
                "expectedText": item.expected_text,
                "actualText": item.actual_text,
                "status": item.status.value,
                "matchedRule": item.matched_rule,
                "decisionReason": item.decision_reason,
                "recognizedText": item.recognized_text,
                "diffs": item.diffs,
            }
            for item in verification_result.items
        ],
    }
    if verification_result.full_document is not None:
        payload["fullDocument"] = {
            "expectedText": verification_result.full_document.expected_text,
            "actualText": verification_result.full_document.actual_text,
            "status": verification_result.full_document.status.value,
            "matchedRule": verification_result.full_document.matched_rule,
            "decisionReason": verification_result.full_document.decision_reason,
            "autoPassEligible": verification_result.full_document.auto_pass_eligible,
            "mismatchLocation": (
                {
                    "boundingBox": (
                        {
                            "left": verification_result.full_document.mismatch_location.bounding_box.left,
                            "top": verification_result.full_document.mismatch_location.bounding_box.top,
                            "width": verification_result.full_document.mismatch_location.bounding_box.width,
                            "height": verification_result.full_document.mismatch_location.bounding_box.height,
                        }
                        if verification_result.full_document.mismatch_location is not None
                        and verification_result.full_document.mismatch_location.bounding_box is not None
                        else None
                    ),
                    "diffSpans": verification_result.full_document.mismatch_location.diff_spans,
                }
                if verification_result.full_document.mismatch_location is not None
                else None
            ),
            "overlaySummary": (
                {
                    "textBlockCount": verification_result.full_document.overlay_summary.text_block_count,
                    "suspiciousBlockCount": verification_result.full_document.overlay_summary.suspicious_block_count,
                    "suspiciousCharCount": verification_result.full_document.overlay_summary.suspicious_char_count,
                    "lowConfidenceBlockCount": verification_result.full_document.overlay_summary.low_confidence_block_count,
                }
                if verification_result.full_document.overlay_summary is not None
                else None
            ),
            "reviewItems": [
                {
                    "blockId": item.block_id,
                    "reason": item.reason,
                    "recognizedText": item.recognized_text,
                    "confidence": item.confidence,
                    "boundingBox": (
                        {
                            "left": item.bounding_box.left,
                            "top": item.bounding_box.top,
                            "width": item.bounding_box.width,
                            "height": item.bounding_box.height,
                        }
                        if item.bounding_box is not None
                        else None
                    ),
                }
                for item in verification_result.full_document.review_items
            ],
        }
    return payload


def serialize_consensus_result(consensus_result) -> dict[str, object]:
    return {
        "summary": {
            "totalBlockCount": consensus_result.summary.total_block_count,
            "agreedBlockCount": consensus_result.summary.agreed_block_count,
            "reviewBlockCount": consensus_result.summary.review_block_count,
            "providerNames": consensus_result.summary.provider_names,
        },
        "fullText": consensus_result.full_text,
        "blocks": [
            {
                "blockId": block.block_id,
                "blockType": block.block_type,
                "bbox": {
                    "left": block.bounding_box.left,
                    "top": block.bounding_box.top,
                    "width": block.bounding_box.width,
                    "height": block.bounding_box.height,
                },
                "finalText": block.final_text,
                "consensusStatus": block.consensus_status.value,
                "recheckCount": block.recheck_count,
                "candidates": [
                    {
                        "providerName": candidate.provider_name,
                        "round": candidate.round_index,
                        "text": candidate.text,
                        "confidence": candidate.confidence,
                        "normalizedText": candidate.normalized_text,
                    }
                    for candidate in block.candidates
                ],
            }
            for block in consensus_result.blocks
        ],
        "reviewItems": [
            {
                "blockId": item.block_id,
                "reason": item.reason,
                "focusBbox": {
                    "left": item.focus_bounding_box.left,
                    "top": item.focus_bounding_box.top,
                    "width": item.focus_bounding_box.width,
                    "height": item.focus_bounding_box.height,
                },
                "providerDisagreements": item.provider_disagreements,
            }
            for item in consensus_result.review_items
        ],
    }
