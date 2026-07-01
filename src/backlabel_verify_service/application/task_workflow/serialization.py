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
    return {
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
