from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)


def test_vllm_capability_omits_unsupported_image_detail() -> None:
    client = OpenAiCompatibleVisionModelClient(
        api_key="local",
        base_url="http://vllm.local/v1",
        model="qwen-vl",
        api_mode="chat_completions",
        supports_image_detail=False,
        max_image_side=3072,
    )

    image_input = client._build_image_input(
        image_bytes=b"png",
        image_mime_type="image/png",
        detail="original",
    )

    assert "detail" not in image_input
    assert client._ocr_crop_max_side == 3072
