"""Extract searchable text from a PDF resume using PyMuPDF."""

import pymupdf

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 50
MAX_RESUME_CHARACTERS = 100_000


class ResumeParserError(ValueError):
    """The supplied file cannot be used as a text-based PDF resume."""


class ResumeLimitError(ResumeParserError):
    """The supplied resume exceeds a processing limit."""


def extract_resume_text(pdf_bytes: bytes) -> str:
    """Return text in reading order or raise a user-friendly error."""
    if not pdf_bytes:
        raise ResumeParserError("The uploaded resume is empty.")

    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ResumeLimitError("The PDF exceeds the 10 MB upload limit.")

    if b"%PDF-" not in pdf_bytes[:1024]:
        raise ResumeParserError("Please upload a valid PDF document.")

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if not document.is_pdf:
                raise ResumeParserError("The uploaded file is not a PDF.")
            if document.needs_pass or document.is_encrypted:
                raise ResumeParserError(
                    "This PDF is password-protected. Upload an unlocked copy."
                )
            if document.page_count == 0:
                raise ResumeParserError("The PDF contains no pages.")
            if document.page_count > MAX_PDF_PAGES:
                raise ResumeLimitError("The PDF must contain 50 pages or fewer.")

            pages = []
            extracted_length = 0

            for page in document:
                page_text = page.get_text("text", sort=True)
                extracted_length += len(page_text)
                if extracted_length > MAX_RESUME_CHARACTERS:
                    raise ResumeLimitError(
                        "The resume contains too much text to analyze."
                    )
                pages.append(page_text)

    except ResumeParserError:
        raise
    except Exception as error:
        raise ResumeParserError(
            "The PDF could not be read. It may be damaged or invalid."
        ) from error

    text = "\n\n".join(pages).strip()

    if not text or not any(character.isalnum() for character in text):
        raise ResumeParserError(
            "No searchable text was found. Upload a text-based PDF; "
            "scanned or image-only resumes require OCR first."
        )

    return text
