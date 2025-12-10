import os
import tempfile

from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "deepseek-ai/DeepSeek-OCR"


def make_test_image():
    img = Image.new("RGB", (800, 240), "white")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 48)
    except Exception:
        font = ImageFont.load_default()

    draw.text((20, 60), "Hello 123\nDeepSeek OCR", fill="black", font=font)
    return img


def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    print("Loading model...")
    try:
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
            _attn_implementation="flash_attention_2",
        )
        print("Loaded with flash_attention_2.")
    except Exception as e:
        print(f"flash_attention_2 not available ({e}). Fallback load.")
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
        )

    model = model.eval()

    if torch.cuda.is_available():
        model = model.cuda().to(torch.bfloat16)

    img = make_test_image()

    with tempfile.TemporaryDirectory() as out_dir:
        img_path = os.path.join(out_dir, "smoke.png")
        img.save(img_path)

        prompt = "<image>\nFree OCR."
        print("Running infer...")
        text = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=img_path,
            output_path=out_dir,
            base_size=512,
            image_size=512,
            crop_mode=False,
            save_results=False,
            test_compress=True,
            eval_mode=True,
        )

    print("---- OCR OUTPUT ----")
    print(text)
    print("--------------------")

    # Soft assertion (OCR may not be exact)
    if text and isinstance(text, str) and len(text.strip()) > 0:
        print("✅ Smoke test passed.")
        return 0

    print("❌ Smoke test failed: empty output.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
