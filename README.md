---
title: DeepSeek OCR Demo (Custom)
sdk: gradio
app_file: app.py
---

# DeepSeek-OCR Demo

This repository provides a lightweight Gradio demo around **deepseek-ai/DeepSeek-OCR**.

## Features
- Free OCR
- Convert to Markdown (structure-preserving)
- Parse Figure
- Locate Object by Reference
- Multiple resolution presets (Tiny → Large + Gundam)

## Local run

```bash
pip install -r requirements.txt
python scripts/smoke_test.py
python app.py
