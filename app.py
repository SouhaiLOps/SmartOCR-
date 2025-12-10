import os
import re
import tempfile

import gradio as gr
import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoTokenizer

import spaces


MODEL_NAME = "deepseek-ai/DeepSeek-OCR"

# ----------------------------
# 1. Load model/tokenizer once
# ----------------------------
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

# Try flash-attn path if available, else fallback
try:
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_safetensors=True,
        _attn_implementation="flash_attention_2",
    )
    print("✅ Loaded with flash_attention_2.")
except Exception as e:
    print(f"⚠️ flash_attention_2 not available ({e}). Falling back...")
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_safetensors=True,
    )

model = model.eval()
print("✅ Model loaded successfully.")

# ----------------------------
# 2. Config
# ----------------------------
SIZE_CONFIGS = {
    "Tiny": {"base_size": 512, "image_size": 512, "crop_mode": False},
    "Small": {"base_size": 640, "image_size": 640, "crop_mode": False},
    "Base": {"base_size": 1024, "image_size": 1024, "crop_mode": False},
    "Large": {"base_size": 1280, "image_size": 1280, "crop_mode": False},
    "Gundam (Recommended)": {"base_size": 1024, "image_size": 640, "crop_mode": True},
}

TASKS = [
    "📝 Free OCR",
    "📄 Convert to Markdown",
    "📈 Parse Figure",
    "🔍 Locate Object by Reference",
]

def build_prompt(task_type: str, ref_text: str | None):
    if task_type == "📝 Free OCR":
        return "<image>\nFree OCR."
    if task_type == "📄 Convert to Markdown":
        return "<image>\n<|grounding|>Convert the document to markdown."
    if task_type == "📈 Parse Figure":
        return "<image>\nParse the figure."
    if task_type == "🔍 Locate Object by Reference":
        if not ref_text or not ref_text.strip():
            raise gr.Error("For the 'Locate' task, you must provide the reference text to find!")
        return f"<image>\nLocate <|ref|>{ref_text.strip()}<|/ref|> in the image."
    return "<image>\nFree OCR."

# Regex to find all det boxes in text
DET_PATTERN = re.compile(r"<\|det\|>\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]<\|/det\|>")

def draw_all_bboxes(original_image: Image.Image, text_result: str):
    matches = list(DET_PATTERN.finditer(text_result))
    if not matches:
        return None, 0

    image_with_bboxes = original_image.copy()
    draw = ImageDraw.Draw(image_with_bboxes)
    w, h = original_image.size

    for match in matches:
        x1n, y1n, x2n, y2n = [int(c) for c in match.groups()]
        # Coordinates normalized in a 1000x1000 space
        x1 = int(x1n / 1000 * w)
        y1 = int(y1n / 1000 * h)
        x2 = int(x2n / 1000 * w)
        y2 = int(y2n / 1000 * h)
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

    return image_with_bboxes, len(matches)

# ----------------------------
# 3. Inference
# ----------------------------
@spaces.GPU
def process_ocr_task(image, model_size, task_type, ref_text):
    if image is None:
        return "Please upload an image first.", None

    prompt = build_prompt(task_type, ref_text)
    config = SIZE_CONFIGS.get(model_size, SIZE_CONFIGS["Gundam (Recommended)"])

    # Move to GPU if available (ZeroGPU provides it inside this function)
    if torch.cuda.is_available():
        model_infer = model.cuda().to(torch.bfloat16)
    else:
        model_infer = model

    with tempfile.TemporaryDirectory() as output_path:
        temp_image_path = os.path.join(output_path, "temp_image.png")
        image.save(temp_image_path)

        print(f"🏃 Running inference with prompt: {prompt}")
        text_result = model_infer.infer(
            tokenizer,
            prompt=prompt,
            image_file=temp_image_path,
            output_path=output_path,
            base_size=config["base_size"],
            image_size=config["image_size"],
            crop_mode=config["crop_mode"],
            save_results=True,
            test_compress=True,
            eval_mode=True,
        )

        # Try to draw all bboxes from text
        result_image_pil, n_boxes = draw_all_bboxes(image, text_result)
        if n_boxes > 0:
            return text_result, result_image_pil

        # If no boxes found, just return text
        return text_result, None

# ----------------------------
# 4. UI
# ----------------------------
with gr.Blocks(title="🐳DeepSeek-OCR🐳", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
# 🐳 Full Demo of DeepSeek-OCR 🐳

**How to use:**
1. Upload an image.
2. Select a resolution (`Gundam` recommended for documents).
3. Choose a task type.
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="🖼️ Upload Image", sources=["upload", "clipboard"])
            model_size = gr.Dropdown(
                choices=list(SIZE_CONFIGS.keys()),
                value="Gundam (Recommended)",
                label="⚙️ Resolution Size",
            )
            task_type = gr.Dropdown(
                choices=TASKS,
                value="📄 Convert to Markdown",
                label="🚀 Task Type",
            )
            ref_text_input = gr.Textbox(
                label="📝 Reference Text (for Locate task)",
                placeholder="e.g., the teacher, 20-10, a red car...",
                visible=False,
            )
            submit_btn = gr.Button("Process Image", variant="primary")

        with gr.Column(scale=2):
            output_text = gr.Textbox(label="📄 Text Result", lines=15, show_copy_button=True)
            output_image = gr.Image(label="🖼️ Image Result (if any)", type="pil")

    def toggle_ref_text_visibility(task):
        return gr.Textbox(visible=(task == "🔍 Locate Object by Reference"))

    task_type.change(fn=toggle_ref_text_visibility, inputs=task_type, outputs=ref_text_input)

    submit_btn.click(
        fn=process_ocr_task,
        inputs=[image_input, model_size, task_type, ref_text_input],
        outputs=[output_text, output_image],
    )

if __name__ == "__main__":
    demo.queue(max_size=20).launch()
