import os

import pytesseract
from docx import Document
from pdf2image import convert_from_path
from PIL import Image
from PyPDF2 import PdfReader


class FileHandler:
    @staticmethod
    def extract_text_from_pdf(pdf_path):
        text = ""
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            if not text.strip():
                images = convert_from_path(pdf_path)
                for i, image in enumerate(images):
                    page_text = pytesseract.image_to_string(image)
                    text += f"\n\n--- OCR Page {i + 1} ---\n\n" + page_text
        except Exception as e:
            print(f"Error processing PDF: {e}")
            return ""
        return text

    @staticmethod
    def extract_text_from_image(image_path):
        try:
            return pytesseract.image_to_string(Image.open(image_path))
        except Exception as e:
            print(f"Error processing image: {e}")
            return ""

    @staticmethod
    def extract_text_from_txt(txt_path):
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"Error reading text file: {e}")
            return ""

    @staticmethod
    def extract_text_from_docx(docx_path):
        try:
            doc = Document(docx_path)
            return "\n".join(para.text for para in doc.paragraphs)
        except Exception as e:
            print(f"Error reading DOCX file: {e}")
            return ""

    @staticmethod
    def process_file(file_path):
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                return FileHandler.extract_text_from_pdf(file_path)
            if ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff"):
                return FileHandler.extract_text_from_image(file_path)
            if ext == ".txt":
                return FileHandler.extract_text_from_txt(file_path)
            if ext == ".docx":
                return FileHandler.extract_text_from_docx(file_path)
            if ext == ".csv":
                import pandas as pd

                return pd.read_csv(file_path).to_string(index=False)
            if ext == ".xlsx":
                import pandas as pd

                return pd.read_excel(file_path).to_string(index=False)

            print(f"Unsupported file type: {file_path}")
            return ""
        except Exception as e:
            print(f"Error processing file {file_path}: {e}")
            return ""
