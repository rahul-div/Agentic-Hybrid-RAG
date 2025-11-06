#!/usr/bin/env python3
"""
Universal Document Converter
Handles conversion of various file formats to text for ingestion into RAG systems.
Supports PDF, DOCX, PPTX, HTML, RTF, and other formats.
"""

import os
import tempfile
import subprocess
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class UniversalDocumentConverter:
    """
    Universal document converter that can handle various file formats.
    Uses multiple conversion engines as fallbacks.
    """

    def __init__(self):
        """Initialize the converter."""
        self.supported_text_extensions = {".txt", ".md", ".markdown", ".rst"}
        self.supported_conversion_extensions = {
            ".pdf",
            ".docx",
            ".doc",
            ".pptx",
            ".ppt",
            ".xlsx",
            ".xls",
            ".html",
            ".htm",
            ".rtf",
            ".odt",
            ".ods",
            ".odp",
        }

    def can_convert(self, file_path: str) -> bool:
        """Check if the file can be converted."""
        ext = Path(file_path).suffix.lower()
        return (
            ext in self.supported_text_extensions
            or ext in self.supported_conversion_extensions
        )

    def convert_to_text(self, file_path: str) -> Tuple[str, bool]:
        """
        Convert a document to text.

        Args:
            file_path: Path to the input file

        Returns:
            Tuple of (text_content, was_converted)
            was_converted is True if conversion was needed, False if it was already text
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_ext = Path(file_path).suffix.lower()

        # Handle text files directly
        if file_ext in self.supported_text_extensions:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                return content, False
            except UnicodeDecodeError:
                # Try with different encoding
                try:
                    with open(file_path, "r", encoding="latin-1") as f:
                        content = f.read()
                    return content, False
                except Exception as e:
                    raise ValueError(f"Could not read text file {file_path}: {e}")

        # Handle files that need conversion
        if file_ext in self.supported_conversion_extensions:
            return self._convert_with_engines(file_path)

        # Unsupported file type - try to read as text anyway
        logger.warning(f"Unsupported file type {file_ext}, trying to read as text")
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            return content, False
        except Exception as e:
            raise ValueError(f"Could not process file {file_path}: {e}")

    def _convert_with_engines(self, file_path: str) -> Tuple[str, bool]:
        """Try multiple conversion engines as fallbacks."""

        # Try markitdown first (Microsoft's tool)
        try:
            content = self._convert_with_markitdown(file_path)
            if content and len(content.strip()) > 0:
                logger.info(f"Successfully converted {file_path} using markitdown")
                return content, True
        except Exception as e:
            logger.debug(f"Markitdown conversion failed for {file_path}: {e}")

        # Try docling as fallback
        try:
            content = self._convert_with_docling(file_path)
            if content and len(content.strip()) > 0:
                logger.info(f"Successfully converted {file_path} using docling")
                return content, True
        except Exception as e:
            logger.debug(f"Docling conversion failed for {file_path}: {e}")

        # Try simple text extraction as last resort
        try:
            content = self._convert_with_simple_extraction(file_path)
            if content and len(content.strip()) > 0:
                logger.info(
                    f"Successfully converted {file_path} using simple extraction"
                )
                return content, True
        except Exception as e:
            logger.debug(f"Simple extraction failed for {file_path}: {e}")

        raise ValueError(f"Could not convert {file_path} with any available engine")

    def _convert_with_markitdown(self, file_path: str) -> str:
        """Convert using markitdown."""
        try:
            from markitdown import MarkItDown

            markitdown = MarkItDown()
            result = markitdown.convert(file_path)
            return result.text_content if result else ""
        except ImportError:
            raise ImportError("markitdown not available")
        except Exception as e:
            raise Exception(f"Markitdown conversion error: {e}")

    def _convert_with_docling(self, file_path: str) -> str:
        """Convert using docling."""
        try:
            from docling.document_converter import DocumentConverter

            converter = DocumentConverter()
            result = converter.convert(file_path)
            return result.document.export_to_markdown()
        except ImportError:
            raise ImportError("docling not available")
        except Exception as e:
            raise Exception(f"Docling conversion error: {e}")

    def _convert_with_simple_extraction(self, file_path: str) -> str:
        """Simple text extraction for common formats."""
        file_ext = Path(file_path).suffix.lower()

        if file_ext == ".pdf":
            return self._extract_pdf_text(file_path)
        elif file_ext in [".docx"]:
            return self._extract_docx_text(file_path)
        elif file_ext in [".html", ".htm"]:
            return self._extract_html_text(file_path)
        else:
            raise ValueError(f"No simple extraction available for {file_ext}")

    def _extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF using PyPDF2."""
        try:
            import PyPDF2

            with open(file_path, "rb") as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except ImportError:
            raise ImportError("PyPDF2 not available for PDF extraction")
        except Exception as e:
            raise Exception(f"PDF extraction error: {e}")

    def _extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX using python-docx."""
        try:
            from docx import Document

            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except ImportError:
            raise ImportError("python-docx not available for DOCX extraction")
        except Exception as e:
            raise Exception(f"DOCX extraction error: {e}")

    def _extract_html_text(self, file_path: str) -> str:
        """Extract text from HTML using BeautifulSoup."""
        try:
            from bs4 import BeautifulSoup

            with open(file_path, "r", encoding="utf-8") as file:
                soup = BeautifulSoup(file.read(), "html.parser")
                return soup.get_text()
        except ImportError:
            raise ImportError("BeautifulSoup not available for HTML extraction")
        except Exception as e:
            raise Exception(f"HTML extraction error: {e}")

    def get_supported_formats(self) -> dict:
        """Get a dictionary of supported formats and their descriptions."""
        return {
            "text_formats": {
                "extensions": list(self.supported_text_extensions),
                "description": "Plain text formats (no conversion needed)",
            },
            "convertible_formats": {
                "extensions": list(self.supported_conversion_extensions),
                "description": "Binary formats that can be converted to text",
            },
            "conversion_engines": [
                "markitdown (Microsoft's universal converter)",
                "docling (Advanced document processing)",
                "simple extraction (PyPDF2, python-docx, BeautifulSoup fallbacks)",
            ],
        }


# Convenience function for one-off conversions
def convert_document_to_text(file_path: str) -> Tuple[str, bool]:
    """
    Convert a document to text using the universal converter.

    Args:
        file_path: Path to the document

    Returns:
        Tuple of (text_content, was_converted)
    """
    converter = UniversalDocumentConverter()
    return converter.convert_to_text(file_path)


if __name__ == "__main__":
    # Test the converter
    import sys

    if len(sys.argv) != 2:
        print("Usage: python universal_document_converter.py <file_path>")
        sys.exit(1)

    file_path = sys.argv[1]

    try:
        converter = UniversalDocumentConverter()
        content, was_converted = converter.convert_to_text(file_path)

        print(f"File: {file_path}")
        print(f"Converted: {was_converted}")
        print(f"Content length: {len(content)} characters")
        print("=" * 50)
        print(content[:500] + ("..." if len(content) > 500 else ""))

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
