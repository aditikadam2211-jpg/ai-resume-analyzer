"""FastAPI entry point for the AI Resume Analyzer."""

import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from analyzer import SemanticModelError, analyze_resume
from resume_parser import (
    MAX_PDF_BYTES,
    ResumeLimitError,
    ResumeParserError,
    extract_resume_text,
)

logger = logging.getLogger(__name__)
MAX_JOB_DESCRIPTION_CHARACTERS = 30_000

app = FastAPI(title="AI Resume Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["POST"],
    allow_headers=["*"],
)


class AnalysisResponse(BaseModel):
    match_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    summary: str


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(
    resume: UploadFile = File(...),
    job_description: str = Form(...),
) -> AnalysisResponse:
    """Analyze one PDF resume and a job description from multipart form data."""
    try:
        description = job_description.strip()

        if not description:
            raise HTTPException(
                status_code=422, detail="Please enter a nonempty job description."
            )

        if len(description) > MAX_JOB_DESCRIPTION_CHARACTERS:
            raise HTTPException(
                status_code=422,
                detail="The job description must contain 30,000 characters or fewer.",
            )

        try:
            # Read at most the limit + 1 instead of reading an unbounded file.
            pdf_bytes = resume.file.read(MAX_PDF_BYTES + 1)
        except Exception as error:
            raise HTTPException(
                status_code=400, detail="The uploaded file could not be read."
            ) from error

        resume_text = extract_resume_text(pdf_bytes)

        # This synchronous endpoint runs in FastAPI's worker thread pool.
        # CPU-bound PDF parsing and inference do not block the event loop.
        result = analyze_resume(resume_text, description)
        return AnalysisResponse(**result)

    except HTTPException:
        raise
    except ResumeLimitError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except ResumeParserError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except SemanticModelError as error:
        logger.exception("Local semantic model failed.")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Unexpected resume analysis failure.")
        raise HTTPException(
            status_code=500, detail="The resume could not be analyzed. Please try again."
        ) from error
    finally:
        resume.file.close()
