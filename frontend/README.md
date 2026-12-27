# AI Resume Analyzer — frontend

React, Vite, CSS and Axios. The frontend submits a PDF resume and job description to your FastAPI endpoint. It has no mock analysis and does not contain any backend implementation.

## Run

Use Node.js 20.19+ (20.x) or 22.12+.

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Using your existing Vite project

You can keep the already-generated package.json, package-lock.json and Vite configuration. Copy `index.html`, `src/main.jsx`, `src/App.jsx` and `src/index.css` into the corresponding locations, overwriting the starter files. Axios was installed separately, so confirm it is listed in your existing package.json. Unused starter assets and App.css can be removed if desired.

Alternatively, use this entire frontend folder as a standalone replacement after backing up your existing folder. Install the dependencies before launching it.

## API contract

POST http://localhost:8000/analyze

Request body: multipart/form-data (the browser creates the multipart boundary).
- resume: PDF file
- job_description: text

Expected JSON response:

```json
{
  "match_score": 85,
  "matched_skills": ["Python"],
  "missing_skills": ["SQL"],
  "summary": "..."
}
```

The backend must permit cross-origin requests from http://localhost:5173 (or the actual origin printed by your existing Vite server). No backend code is included. Until it is running, submitting the form will display a real connection error rather than fabricated results.

To validate the production bundle, run `npm run build`.
