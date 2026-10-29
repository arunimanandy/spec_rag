"""
PdfConverter: Converts PDF files to DOCX for processing by existing parsers.
Uses pdf2docx which preserves table structure and font metadata.
"""
import os
import tempfile
from pdf2docx import Converter


def convert_pdf_to_docx(pdf_path: str, output_dir: str = None) -> str:
    """Convert a PDF file to DOCX format.

    Args:
        pdf_path: Path to the input PDF file.
        output_dir: Directory for the output DOCX. If None, uses a temp directory.

    Returns:
        Path to the generated DOCX file.
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="pdf2docx_")

    basename = os.path.splitext(os.path.basename(pdf_path))[0]
    docx_path = os.path.join(output_dir, f"{basename}.docx")

    cv = Converter(pdf_path)
    cv.convert(docx_path)
    cv.close()

    return docx_path
