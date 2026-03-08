import os
import re
import logging
from pathlib import Path
from typing import Dict
import fitz  # PyMuPDF
from docx import Document

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_document(file_path: str, output_dir: str = "outputs/clean_text") -> Dict[str, str]:
    """Main function to parse any document type (PDF or Word)."""
    try:
        logger.info(f"Processing: {file_path}")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_ext = Path(file_path).suffix.lower()

        if file_ext == '.pdf':
            raw_text = parse_pdf(file_path)
        elif file_ext in ['.docx', '.doc']:
            raw_text = parse_word(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")

        cleaned_text = clean_text(raw_text)
        output_path = save_clean_text(cleaned_text, file_path, output_dir)

        logger.info(f"✓ Successfully processed: {file_path}")

        return {
            'status': 'success',
            'text': cleaned_text,
            'output_path': output_path,
            'char_count': len(cleaned_text),
            'word_count': len(cleaned_text.split())
        }

    except Exception as e:
        logger.error(f"✗ Failed to process {file_path}: {str(e)}")
        return {
            'status': 'error',
            'text': '',
            'output_path': '',
            'error': str(e)
        }


def parse_pdf(pdf_path: str) -> str:
    """Extract text from PDF (digital only)."""
    try:
        logger.info("Extracting text from PDF (digital only)...")
        pdf_document = fitz.open(pdf_path)
        text = ""

        for page_num in range(len(pdf_document)):
            page = pdf_document[page_num]
            text += page.get_text()

        pdf_document.close()
        return text

    except Exception as e:
        logger.error(f"Error parsing PDF: {str(e)}")
        raise


def parse_word(docx_path: str) -> str:
    """Extract text from Word document (.docx)."""
    try:
        doc = Document(docx_path)
        text = ""

        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"

        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
                text += "\n"

        return text

    except Exception as e:
        logger.error(f"Error parsing Word document: {str(e)}")
        raise


def clean_text(raw_text: str) -> str:
    """Clean and normalize extracted text."""
    if not raw_text:
        return ""

    text = raw_text.replace('\x00', '').replace('\ufffd', '')
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
    return text.strip()


def save_clean_text(text: str, original_path: str, output_dir: str) -> str:
    """Save cleaned text to a file."""
    os.makedirs(output_dir, exist_ok=True)
    original_name = Path(original_path).stem
    output_filename = f"{original_name}_cleaned.txt"
    output_path = os.path.join(output_dir, output_filename)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

    logger.info(f"Saved cleaned text to: {output_path}")
    return output_path


if __name__ == "__main__":
    # print("Document Parser Test")
    # print("=" * 50)

    # test_file = "test_documents/sample.pdf"

    # if os.path.exists(test_file):
    #     result = parse_document(test_file)
    #     print(f"\nStatus: {result['status']}")
    #     print(f"Characters: {result.get('char_count', 0)}")
    #     print(f"Words: {result.get('word_count', 0)}")
    #     print(f"Output: {result.get('output_path', 'N/A')}")
    # else:
    #     print(f"\nTest file not found: {test_file}")
    #     print("Please add test documents to test_documents/ folder")

    print("Document Parser Test")
    print("=" * 50)

    input_folder = Path("../test_documents")
    pdf_files = list(input_folder.glob("*.pdf"))

    if not pdf_files:
        print("❌ No PDF files found in test_documents/")
        print("Please add policy PDFs and try again.")
    else:
        print(f"📂 Found {len(pdf_files)} PDF(s) to process.\n")

        for i, pdf_file in enumerate(pdf_files, 1):
            print(f"[{i}/{len(pdf_files)}] Processing: {pdf_file.name}")
            result = parse_document(str(pdf_file))

            print(f"   → Status: {result['status']}")
            print(f"   → Characters: {result.get('char_count', 0)}")
            print(f"   → Words: {result.get('word_count', 0)}")
            print(f"   → Output: {result.get('output_path', 'N/A')}")
            print("-" * 60)

        print("🎉 All PDF files processed successfully!")
