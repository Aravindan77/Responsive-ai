"""
AutoSupport — OCR / Vision Module
===================================
Extracts support ticket text from uploaded screenshots using the
Groq Vision API (Llama 4 Scout — multimodal, no system dependencies).

Why Vision API vs Tesseract:
  - No binary install required on Windows
  - Understands context (ignores UI chrome, extracts only the ticket body)
  - Works on blurry / low-res screenshots
  - Automatically cleans up extracted text

Usage:
    from utils.ocr import extract_ticket_from_image
    text = extract_ticket_from_image(image_bytes, groq_api_key)
"""

import base64
from typing import Optional


VISION_MODEL   = "meta-llama/llama-4-scout-17b-16e-instruct"
VISION_PROMPT  = """\
This image is a screenshot of a customer support ticket or message.
Your task:
1. Extract ONLY the customer's message/complaint text from the image.
2. Ignore all UI elements (buttons, navigation, headers, footers, timestamps, avatars).
3. Return the plain text of the ticket exactly as written by the customer.
4. If no support ticket text is found, reply with: [NO TICKET TEXT FOUND]

Output the extracted ticket text only, with no extra commentary."""


def extract_ticket_from_image(
    image_bytes: bytes,
    groq_api_key: str,
    mime_type: str = "image/png",
) -> dict:
    """
    Use Groq Vision API to OCR a support ticket screenshot.

    Args:
        image_bytes   : Raw image bytes (PNG / JPEG / WEBP).
        groq_api_key  : Groq API key.
        mime_type     : MIME type of the image (default: image/png).

    Returns:
        dict with keys:
            text    : Extracted ticket text (str)
            model   : Vision model used
            success : bool
            error   : str | None
    """
    if not groq_api_key:
        return {"text": "", "model": VISION_MODEL,
                "success": False, "error": "No Groq API key provided."}

    # Encode image as base64 data URL
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    try:
        from groq import Groq

        client  = Groq(api_key=groq_api_key)
        chat    = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                        {
                            "type": "text",
                            "text": VISION_PROMPT,
                        },
                    ],
                }
            ],
            max_tokens=512,
            temperature=0.1,
        )

        extracted = chat.choices[0].message.content.strip()

        # Detect explicit "no ticket" response
        if "[NO TICKET TEXT FOUND]" in extracted.upper():
            return {
                "text":    "",
                "model":   VISION_MODEL,
                "success": False,
                "error":   "No support ticket text detected in the image.",
            }

        return {
            "text":    extracted,
            "model":   VISION_MODEL,
            "success": True,
            "error":   None,
        }

    except Exception as e:
        return {
            "text":    "",
            "model":   VISION_MODEL,
            "success": False,
            "error":   str(e),
        }
