"""Local semantic similarity, dictionary-based skill matching, and analysis."""

import re
from threading import Lock
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEMANTIC_WEIGHT = 0.70
SKILL_WEIGHT = 0.30

# Canonical label -> alternative spellings. The canonical label is always
# matched too. Extend this dictionary to support additional domains/skills.
SKILL_DICTIONARY: Dict[str, Tuple[str, ...]] = {
    "Python": ("python3", "python 3"),
    "JavaScript": ("javascript", "js", "ecmascript"),
    "TypeScript": ("typescript",),
    "Java": (),
    "C++": ("cpp", "c plus plus"),
    "C#": ("c sharp", "csharp"),
    "C": ("c programming", "c language", "embedded c"),
    "Go": ("golang", "go programming", "go language"),
    "Rust": ("rust programming",),
    "Kotlin": (),
    "Swift": ("swift programming",),
    "PHP": (),
    "Ruby": ("ruby on rails",),
    "Scala": (),
    "R": ("r programming", "r language", "rstudio"),
    "MATLAB": (),
    "Bash": ("shell scripting", "bash scripting"),
    "PowerShell": (),
    "HTML": ("html5",),
    "CSS": ("css3",),
    "React": ("react.js", "reactjs", "react js"),
    "Vue": ("vue.js", "vuejs", "vue js"),
    "Angular": ("angularjs", "angular.js"),
    "Next.js": ("nextjs", "next js"),
    "Node.js": ("nodejs", "node js"),
    "Express.js": ("expressjs", "express js", "express.js"),
    "FastAPI": ("fast api",),
    "Flask": (),
    "Django": (),
    "Spring Boot": ("springboot",),
    ".NET": ("dotnet", "asp.net", "asp net", ".net core"),
    "REST APIs": ("rest api", "restful api", "restful apis", "restful services"),
    "GraphQL": ("graph ql",),
    "Tailwind CSS": ("tailwindcss", "tailwind"),
    "Bootstrap": ("bootstrap css",),
    "SQL": ("structured query language",),
    "PostgreSQL": ("postgres", "postgre sql"),
    "MySQL": ("my sql",),
    "SQLite": ("sqlite3",),
    "Microsoft SQL Server": ("sql server", "mssql"),
    "MongoDB": ("mongo db", "mongo"),
    "Redis": (),
    "NoSQL": ("no sql",),
    "Elasticsearch": ("elastic search",),
    "Git": (),
    "GitHub": (),
    "GitLab": (),
    "Linux": ("gnu/linux", "ubuntu"),
    "Docker": ("docker containers",),
    "Kubernetes": ("k8s",),
    "AWS": ("amazon web services",),
    "Azure": ("microsoft azure",),
    "Google Cloud": ("gcp", "google cloud platform"),
    "Terraform": (),
    "Ansible": (),
    "Jenkins": (),
    "GitHub Actions": (),
    "CI/CD": ("ci-cd", "ci cd", "continuous integration", "continuous delivery", "continuous deployment"),
    "DevOps": ("dev ops",),
    "Apache Kafka": ("kafka",),
    "Apache Spark": ("pyspark", "spark"),
    "Apache Airflow": ("airflow",),
    "Machine Learning": ("machine-learning",),
    "Deep Learning": ("deep-learning",),
    "Natural Language Processing": ("nlp",),
    "Computer Vision": (),
    "Generative AI": ("gen ai", "genai", "generative artificial intelligence"),
    "Large Language Models": ("llm", "llms", "large language model"),
    "PyTorch": ("torch",),
    "TensorFlow": ("tensor flow",),
    "Keras": (),
    "Scikit-learn": ("sklearn", "scikit learn"),
    "Pandas": (),
    "NumPy": ("num py",),
    "OpenCV": ("open cv",),
    "Hugging Face": ("huggingface",),
    "Data Analysis": ("data analytics",),
    "Data Engineering": (),
    "Data Visualization": ("data visualisation",),
    "Statistics": ("statistical analysis",),
    "Excel": ("microsoft excel", "ms excel"),
    "Power BI": ("powerbi",),
    "Tableau": (),
    "ETL": ("extract transform load",),
    "Unit Testing": ("unit tests", "unit test"),
    "Pytest": (),
    "Selenium": (),
    "Playwright": (),
    "Jest": ("jest testing",),
    "Cypress": ("cypress testing",),
    "Test Automation": ("automated testing", "automation testing"),
    "Agile": ("agile methodology", "agile development"),
    "Scrum": (),
    "Jira": (),
    "Cybersecurity": ("cyber security", "information security"),
    "Networking": ("computer networking", "network administration"),
    "Microservices": ("micro services", "microservice"),
    "System Design": (),
    "Data Structures": ("data structures and algorithms", "dsa"),
    "Algorithms": ("algorithm design",),
    "Figma": (),
    "UI/UX": ("ui ux", "ux design", "user experience design", "user interface design"),
    "Adobe Photoshop": ("photoshop",),
    "Digital Marketing": ("online marketing",),
    "SEO": ("search engine optimization", "search engine optimisation"),
    "Google Analytics": (),
    "Content Writing": ("copywriting", "content creation"),
    "Sales": ("business development",),
    "CRM": ("customer relationship management",),
    "Salesforce": (),
    "Project Management": (),
    "Product Management": (),
    "Financial Analysis": (),
    "Accounting": ("financial accounting",),
    "Communication": ("communication skills", "verbal communication", "written communication"),
    "Teamwork": ("team work", "collaboration"),
    "Leadership": ("team leadership", "people management"),
    "Problem Solving": ("problem-solving",),
}


def _alias_pattern(alias: str) -> str:
    """Match full terms, allowing whitespace variation in multiword aliases."""
    return r"\s+".join(re.escape(part) for part in alias.split())


def _compile_patterns() -> Dict[str, re.Pattern]:
    patterns = {}
    # Bare language names C, R, and Go are intentionally excluded because they
    # occur frequently in ordinary text; their explicit aliases remain usable.
    ambiguous_labels = {"C", "R", "Go"}

    for skill, aliases in SKILL_DICTIONARY.items():
        labels = aliases if skill in ambiguous_labels else (skill, *aliases)
        terms = sorted(set(labels), key=len, reverse=True)

        if terms:
            alternatives = "|".join(_alias_pattern(alias) for alias in terms)
            patterns[skill] = re.compile(
                r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.IGNORECASE
            )

    return patterns


def extract_skills(text: str) -> List[str]:
    """Return unique canonical skills in alphabetically sorted order."""
    return sorted(
        (
            skill
            for skill, pattern in _compile_patterns().items()
            if pattern.search(text)
        ),
        key=str.casefold,
    )


class SemanticModelError(RuntimeError):
    """A local embedding model could not be initialized or executed."""


# Protect first-time model loading and inference so concurrent requests do not
# use the same model at the same time. Model weights are cached locally by the
# sentence-transformers library; no remote inference API is used.
_model = None
_model_lock = Lock()


def _get_model():
    global _model
    if _model is None:
        # Delay importing/loading until the first valid analysis request.
        # This lets the API start and validate input before downloading weights.
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def _embed_document(model, text: str) -> np.ndarray:
    """Compute a token-weighted document vector without truncating long text."""
    tokenizer = model.tokenizer
    chunk_size = model.max_seq_length - tokenizer.num_special_tokens_to_add(
        pair=False
    )

    if chunk_size <= 0:
        raise ValueError("The embedding model has an invalid sequence length.")

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )

    if not token_ids:
        raise ValueError("No tokens could be extracted for semantic analysis.")

    # Split the full document into consecutive windows, then average their
    # normalized embeddings using token counts so a short tail has less weight.
    windows = [
        token_ids[start:start + chunk_size]
        for start in range(0, len(token_ids), chunk_size)
    ]
    chunks = [
        tokenizer.decode(window, skip_special_tokens=True)
        for window in windows
    ]
    embeddings = model.encode(
        chunks,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.average(
        embeddings, axis=0, weights=[len(window) for window in windows]
    )


def calculate_semantic_similarity(resume_text: str, job_description: str) -> float:
    """Return clipped cosine similarity in the range 0 to 1."""
    try:
        with _model_lock:
            model = _get_model()
            resume_vector = _embed_document(model, resume_text)
            job_vector = _embed_document(model, job_description)

        cosine = float(
            cosine_similarity([resume_vector], [job_vector])[0][0]
        )

        if not np.isfinite(cosine):
            raise ValueError("The model returned a non-finite similarity.")

        return max(0.0, min(1.0, cosine))

    except Exception as error:
        raise SemanticModelError(
            "The semantic model could not complete the analysis. Ensure "
            "the backend dependencies are installed and the initial model "
            "download has completed, then try again."
        ) from error


def _make_summary(
    score: int,
    semantic_similarity: float,
    matched: List[str],
    missing: List[str],
) -> str:
    if score >= 80:
        alignment = "strong"
    elif score >= 60:
        alignment = "moderate"
    else:
        alignment = "limited"

    parts = [
        f"Your resume shows {alignment} overall alignment with the job "
        f"description ({score}% match). The semantic similarity is "
        f"{semantic_similarity * 100:.1f}%."
    ]
    required_count = len(matched) + len(missing)

    if not required_count:
        parts.append(
            "No skills in the current dictionary were recognized in the "
            "job description, so the score is based only on semantic similarity."
        )
    else:
        parts.append(
            f"The resume mentions {len(matched)} of the {required_count} "
            "recognized skills mentioned in the job description."
        )

        if missing:
            parts.append(
                f"Skills not detected in the resume: {', '.join(missing)}. "
                "If you genuinely possess these skills, add relevant examples "
                "of how you have used them."
            )
        else:
            parts.append("All recognized job-description skills were detected.")

    parts.append(
        "This is a text-based estimate, not a verification of proficiency "
        "or a prediction of hiring success."
    )
    return " ".join(parts)


def analyze_resume(resume_text: str, job_description: str) -> dict:
    """Analyze a validated resume against a nonempty job description."""
    resume_skills = set(extract_skills(resume_text))
    job_skills = set(extract_skills(job_description))
    matched = sorted(resume_skills & job_skills, key=str.casefold)
    missing = sorted(job_skills - resume_skills, key=str.casefold)

    semantic_similarity = calculate_semantic_similarity(
        resume_text, job_description
    )

    if job_skills:
        skill_coverage = len(matched) / len(job_skills)
        weighted_score = (
            SEMANTIC_WEIGHT * semantic_similarity
            + SKILL_WEIGHT * skill_coverage
        )
    else:
        # Avoid penalizing a role that the current dictionary does not cover.
        weighted_score = semantic_similarity

    match_score = round(100 * max(0.0, min(1.0, weighted_score)))

    return {
        "match_score": match_score,
        "matched_skills": matched,
        "missing_skills": missing,
        "summary": _make_summary(
            match_score, semantic_similarity, matched, missing
        ),
    }
