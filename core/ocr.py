import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
import io
import os
import logging

logger = logging.getLogger(__name__)

# Note: On Windows, you might need to set:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def is_scanned_pdf(pdf_path: str, text_threshold: int = 50) -> bool:
    """
    Check if a PDF is scanned (image-based) or digital (text-based).
    """
    try:
        doc = fitz.open(pdf_path)
        total_text = ""
        # Check first 3 pages for speed
        for page_num in range(min(3, len(doc))):
            total_text += doc[page_num].get_text()
        doc.close()
        return len(total_text.strip()) < text_threshold
    except Exception as e:
        logger.error(f"Error checking if PDF is scanned: {e}")
        return True 

def extract_text_digital(pdf_path: str) -> str:
    """Extract text from a digital PDF using PyMuPDF."""
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text()
        doc.close()
        return full_text.strip()
    except Exception as e:
        logger.error(f"Digital extraction failed: {e}")
        return ""

def extract_text_ocr(pdf_path: str, dpi: int = 200) -> str:
    """Extract text from a scanned PDF using OCR."""
    try:
        logger.info(f"Running OCR on: {pdf_path}")
        images = convert_from_path(pdf_path, dpi=dpi)
        full_text = ""
        for i, image in enumerate(images):
            # eng+tel for English and Telugu support
            page_text = pytesseract.image_to_string(image, lang="eng+tel")
            full_text += f"\n{page_text}"
        return full_text.strip()
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        return ""

def extract_text_smart(pdf_path: str) -> dict:
    """Auto-detects PDF type and uses the best extraction method."""
    if not os.path.exists(pdf_path):
        return {"text": "", "method": "error", "success": False}

    scanned = is_scanned_pdf(pdf_path)
    
    if scanned:
        text = extract_text_ocr(pdf_path)
        method = "ocr"
    else:
        text = extract_text_digital(pdf_path)
        method = "digital"

    # Fallback if digital extraction yielded almost nothing
    if method == "digital" and len(text) < 100:
        logger.info("Digital extraction poor, falling back to OCR...")
        text = extract_text_ocr(pdf_path)
        method = "ocr_fallback"

    return {
        "text": text,
        "method": method,
        "success": bool(text),
        "char_count": len(text)
    }
