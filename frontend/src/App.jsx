import { useRef, useState } from 'react';
import axios from 'axios';

const API_URL = 'http://localhost:8000/analyze';

function validateAnalysis(data) {
  const validSkills = (value) =>
    Array.isArray(value) && value.every((skill) => typeof skill === 'string');

  if (
    !data ||
    typeof data.match_score !== 'number' ||
    !Number.isFinite(data.match_score) ||
    data.match_score < 0 ||
    data.match_score > 100 ||
    !validSkills(data.matched_skills) ||
    !validSkills(data.missing_skills) ||
    typeof data.summary !== 'string'
  ) {
    throw new Error('The server returned an unexpected analysis format.');
  }

  return data;
}

function getErrorMessage(error) {
  if (!axios.isAxiosError(error)) {
    return error instanceof Error ? error.message : 'An unexpected error occurred.';
  }

  if (!error.response) {
    return 'Could not reach the analysis server. Check that FastAPI is running at localhost:8000 and allows requests from this frontend.';
  }

  const { status, data } = error.response;

  if (typeof data?.detail === 'string' && data.detail.trim()) {
    return data.detail;
  }

  if (Array.isArray(data?.detail)) {
    const messages = data.detail
      .map((item) => item?.msg)
      .filter((message) => typeof message === 'string');
    if (messages.length) return messages.join(' ');
  }

  if (status === 413) return 'The resume is too large for the server.';
  if (status === 415) return 'The server does not support this file type.';
  if (status === 422) return 'The server rejected the submitted resume or job description.';
  if (status >= 500) return 'The analysis server encountered an error. Please try again.';

  return 'The analysis request failed (HTTP ' + status + '). Please try again.';
}

function formatFileSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function Skills({ title, skills, type, emptyText }) {
  return (
    <section className={'skills-section ' + type}>
      <div className="section-heading">
        <h3>{title}</h3>
        <span className="count">{skills.length}</span>
      </div>
      {skills.length ? (
        <ul className="skill-list">
          {skills.map((skill, index) => (
            <li className="skill" key={index + '-' + skill}>{skill}</li>
          ))}
        </ul>
      ) : (
        <p className="muted no-skills">{emptyText}</p>
      )}
    </section>
  );
}

export default function App() {
  const [resume, setResume] = useState(null);
  const [jobDescription, setJobDescription] = useState('');
  const [analysis, setAnalysis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);

  const fileInput = useRef(null);
  const submitting = useRef(false);

  function selectFile(file) {
    if (submitting.current || !file) return;

    setError('');
    setAnalysis(null);

    const isPdf = file.type === 'application/pdf' ||
      file.name.toLowerCase().endsWith('.pdf');

    if (!isPdf || file.size === 0) {
      setResume(null);
      setError(!isPdf ? 'Please select a PDF resume.' : 'The selected PDF is empty.');
      return;
    }

    setResume(file);
  }

  function clearResume() {
    setResume(null);
    setAnalysis(null);
    setError('');
    if (fileInput.current) fileInput.current.value = '';
  }

  function handleFileChange(event) {
    selectFile(event.target.files?.[0]);
    event.target.value = '';
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    if (submitting.current) return;

    const files = event.dataTransfer.files;
    if (files.length !== 1) {
      setError('Please upload one PDF resume at a time.');
      return;
    }
    selectFile(files[0]);
  }

  function handleDescriptionChange(event) {
    setJobDescription(event.target.value);
    setAnalysis(null);
    setError('');
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (submitting.current) return;

    setError('');
    setAnalysis(null);

    if (!resume) {
      setError('Please upload a PDF resume.');
      fileInput.current?.focus();
      return;
    }

    const description = jobDescription.trim();
    if (!description) {
      setError('Please enter a job description.');
      document.getElementById('job-description')?.focus();
      return;
    }

    const formData = new FormData();
    formData.append('resume', resume);
    formData.append('job_description', description);

    submitting.current = true;
    setLoading(true);

    try {
      // Axios and the browser set the multipart boundary automatically.
      const response = await axios.post(API_URL, formData);
      setAnalysis(validateAnalysis(response.data));
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    } finally {
      submitting.current = false;
      setLoading(false);
    }
  }

  const score = analysis?.match_score;
  const formattedScore = analysis
    ? new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 }).format(score)
    : '';

  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">R</span>
            <span>Resume Analyzer</span>
          </div>
          <span className="header-detail">Resume &amp; job matching</span>
        </div>
      </header>

      <main className="page">
        <div className="page-intro">
          <h1>AI Resume Analyzer</h1>
          <p>Compare your resume with a job description and discover where your skills align.</p>
        </div>

        <div className="dashboard">
          <section className="card input-card" aria-labelledby="input-heading">
            <div className="card-heading">
              <h2 id="input-heading">Resume details</h2>
              <p>Provide your resume and the role you want to apply for.</p>
            </div>

            <form onSubmit={handleSubmit} noValidate>
              <div className="field">
                <label className="field-label" htmlFor="resume">Resume <span className="required">*</span></label>
                <div
                  className={'upload-zone' + (dragging ? ' dragging' : '') + (resume ? ' has-file' : '')}
                  onDragOver={(event) => {
                    event.preventDefault();
                    if (!loading) setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                >
                  <input
                    ref={fileInput}
                    className="visually-hidden"
                    type="file"
                    id="resume"
                    accept=".pdf,application/pdf"
                    onChange={handleFileChange}
                    disabled={loading}
                    aria-describedby="resume-hint"
                    aria-required="true"
                  />
                  <label className={'upload-label' + (loading ? ' disabled' : '')} htmlFor="resume">
                    <span className="upload-icon" aria-hidden="true">{resume ? '✓' : '↑'}</span>
                    <strong className="upload-title">{resume ? resume.name : 'Click to upload or drag and drop'}</strong>
                    <span id="resume-hint" className="upload-hint">
                      {resume ? formatFileSize(resume.size) + ' · PDF document' : 'PDF files only'}
                    </span>
                    {resume && <span className="change-file">Choose a different file</span>}
                  </label>
                </div>
                {resume && (
                  <button className="remove-file" type="button" onClick={clearResume} disabled={loading}>
                    Remove file
                  </button>
                )}
              </div>

              <div className="field description-field">
                <label className="field-label" htmlFor="job-description">
                  Job description <span className="required">*</span>
                </label>
                <textarea
                  id="job-description"
                  name="job_description"
                  rows={9}
                  value={jobDescription}
                  onChange={handleDescriptionChange}
                  placeholder="Paste the job requirements, responsibilities, and required skills here..."
                  required
                  disabled={loading}
                />
                <span className="character-count" aria-label="Character count">
                  {jobDescription.length.toLocaleString()} characters
                </span>
              </div>

              {error && (
                <div className="error-message" role="alert">
                  <strong>Unable to continue</strong>
                  <span>{error}</span>
                </div>
              )}

              <button className="analyze-button" type="submit" disabled={loading}>
                {loading && <span className="spinner" aria-hidden="true" />}
                {loading ? 'Analyzing resume…' : 'Analyze Resume'}
                {!loading && <span aria-hidden="true">→</span>}
              </button>
            </form>
          </section>

          <section className="card results-card" aria-labelledby="results-heading" aria-busy={loading}>
            <div className="card-heading">
              <h2 id="results-heading">Analysis results</h2>
              <p>See how closely your resume matches the role.</p>
            </div>

            <div className="results-content" aria-live="polite">
              {loading ? (
                <div className="empty-state">
                  <span className="spinner large-spinner" aria-hidden="true" />
                  <h3>Analyzing your resume</h3>
                  <p>Comparing your resume with the job description. This may take a moment.</p>
                </div>
              ) : analysis ? (
                <>
                  <div className="score-panel">
                    <div
                      className="score-ring"
                      style={{ '--score': score + '%' }}
                      role="img"
                      aria-label={'Match score: ' + formattedScore + ' percent'}
                    >
                      <div className="score-ring-inner">
                        <strong>{formattedScore}<small>%</small></strong>
                      </div>
                    </div>
                    <div className="score-copy">
                      <h3>Match score</h3>
                      <p>Similarity between your resume and the job description.</p>
                    </div>
                  </div>

                  <Skills title="Matched skills" skills={analysis.matched_skills} type="matched" emptyText="No matched skills were returned." />
                  <Skills title="Missing skills" skills={analysis.missing_skills} type="missing" emptyText="No missing skills were returned." />

                  <section className="summary-section">
                    <h3>AI analysis summary</h3>
                    <p className="summary-text">{analysis.summary.trim() || 'The server returned no summary.'}</p>
                  </section>
                </>
              ) : (
                <div className="empty-state">
                  <div className="empty-graphic" aria-hidden="true">
                    <span /><span /><span /><span />
                  </div>
                  <h3>Ready when you are</h3>
                  <p>Upload a PDF, paste a job description, and click Analyze Resume to see your results here.</p>
                </div>
              )}
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
