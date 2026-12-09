import { useEffect, useRef, useState } from "react";
import { API_URL } from "./api.js";
import { ReviewPanel, VerifyStrip } from "./review.jsx";
import {
  FilePicker,
  MappingResults,
  RubricReview,
  Scorecard,
  fmt,
} from "./components.jsx";

const initialProgress = {
  question: { total: 0, ready: 0, active: null },
  answer: { total: 0, ready: 0, active: null },
};

// ---------------------------------------------------------------- app

export default function App() {
  const [questionFile, setQuestionFile] = useState(null);
  const [answerFile, setAnswerFile] = useState(null);
  const [keyFile, setKeyFile] = useState(null);
  const [grade, setGrade] = useState(true);
  const [verify, setVerify] = useState(true);
  const [passMark, setPassMark] = useState("");
  const [kbs, setKbs] = useState([]);
  const [kbId, setKbId] = useState("");
  const [previous, setPrevious] = useState([]);
  const [status, setStatus] = useState("Add the question paper and answer booklet to begin.");
  const [progress, setProgress] = useState(initialProgress);
  const [pages, setPages] = useState({ question: [], answer: [] });
  const [matched, setMatched] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [jobId, setJobId] = useState("");
  const [examId, setExamId] = useState("");
  const [rubricProgress, setRubricProgress] = useState(null);
  const [rubricRefresh, setRubricRefresh] = useState(0);
  const [live, setLive] = useState([]);
  const [evaluation, setEvaluation] = useState(null);
  const [tab, setTab] = useState("scorecard");
  const [verification, setVerification] = useState(null);
  const [verifyProgress, setVerifyProgress] = useState(null);
  const eventSource = useRef(null);

  useEffect(() => () => eventSource.current?.close(), []);

  useEffect(() => {
    fetch(`${API_URL}/api/knowledge-bases`)
      .then((response) => response.json())
      .then((list) => {
        setKbs(list);
        if (list.length) setKbId(list[0].kb_id);
      })
      .catch(() => {});
    refreshPrevious();
  }, []);

  function refreshPrevious() {
    fetch(`${API_URL}/api/jobs`)
      .then((response) => response.json())
      .then(setPrevious)
      .catch(() => {});
  }

  function updateProgress(document, update) {
    setProgress((current) => ({
      ...current,
      [document]: { ...current[document], ...update },
    }));
  }

  function resetGrading() {
    setRubricProgress(null);
    setLive([]);
    setEvaluation(null);
    setVerification(null);
    setVerifyProgress(null);
  }

  function listen(id) {
    eventSource.current?.close();
    const source = new EventSource(`${API_URL}/api/jobs/${id}/events`);
    eventSource.current = source;
    const on = (name, handler) =>
      source.addEventListener(name, (event) => handler(JSON.parse(event.data)));
    on("status", (data) => setStatus(data.message));
    on("page_count", (data) => updateProgress(data.document, { total: data.total }));
    on("page_started", (data) => {
      updateProgress(data.document, { active: data.page });
      setStatus(`Transcribing ${data.document} page ${data.page} of ${data.total}…`);
    });
    on("page_result", (result) => {
      setPages((current) => ({
        ...current,
        [result.document]: [...current[result.document], result],
      }));
      updateProgress(result.document, { ready: result.page, active: null });
    });
    on("matched", (result) => {
      setMatched(result.markdown);
      setStatus("Questions and answers mapped.");
    });
    on("items_parsed", (data) => setExamId(data.exam_id || ""));
    on("rubric_ready", (data) => {
      setRubricProgress({ index: data.index, total: data.total });
      setStatus(`Building rubrics… ${data.index}/${data.total}`);
    });
    on("rubrics_loaded", (data) => setStatus(`Using ${data.count} saved rubrics.`));
    on("question_graded", (data) => {
      setLive((current) => [...current.filter((q) => q.qid !== data.result.qid), data.result]);
      setStatus(`Grading… ${data.index}/${data.total}`);
    });
    on("scorecard", (data) => {
      setEvaluation(data.evaluation);
      setLive([]);
      setTab("scorecard");
    });
    on("verification_started", (data) => {
      setVerifyProgress({ index: 0, total: data.total });
      setStatus(`Verifying with ${data.model}…`);
    });
    on("question_verified", (data) => {
      setVerifyProgress({ index: data.index, total: data.total });
      setStatus(`Verifying… ${data.index}/${data.total}`);
    });
    on("verification_done", (data) => {
      setVerification({ ...data.verification, decisions: {} });
      setVerifyProgress(null);
    });
    on("complete", (data) => {
      setStatus(data.message || "Done.");
      setRunning(false);
      source.close();
      refreshPrevious();
      setRubricRefresh((current) => current + 1);
    });
    source.addEventListener("job_error", (event) => {
      if (event.data) setError(JSON.parse(event.data).message);
      setRunning(false);
      source.close();
    });
  }

  async function startMapping() {
    if (!questionFile || !answerFile) return;
    setRunning(true);
    setError("");
    setMatched("");
    setPages({ question: [], answer: [] });
    setProgress(initialProgress);
    resetGrading();
    setExamId("");
    setStatus("Uploading files…");

    const form = new FormData();
    form.append("question_file", questionFile);
    form.append("answer_file", answerFile);
    if (keyFile) form.append("key_file", keyFile);
    form.append("grade", grade ? "true" : "false");
    form.append("verify", verify ? "true" : "false");
    form.append("kb_id", kbId);
    if (passMark) form.append("boundary_marks", passMark);

    try {
      const response = await fetch(`${API_URL}/api/jobs`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Could not start the job.");
      setJobId(body.job_id);
      listen(body.job_id);
    } catch (requestError) {
      setError(requestError.message);
      setRunning(false);
    }
  }

  async function regrade() {
    if (!jobId) return;
    setRunning(true);
    setError("");
    resetGrading();
    setStatus("Re-grading from the saved mapping…");
    const form = new FormData();
    form.append("kb_id", kbId);
    if (passMark) form.append("boundary_marks", passMark);
    try {
      const response = await fetch(`${API_URL}/api/jobs/${jobId}/evaluate`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Could not start grading.");
      listen(body.job_id);
    } catch (requestError) {
      setError(requestError.message);
      setRunning(false);
    }
  }

  async function rebuildRubrics(file) {
    if (!examId || !file) return;
    setRunning(true);
    setError("");
    setStatus("Rebuilding rubrics from the marking scheme…");
    const form = new FormData();
    form.append("key_file", file);
    form.append("kb_id", kbId);
    form.append("force", "true");
    try {
      const response = await fetch(`${API_URL}/api/exams/${examId}/rubrics`, {
        method: "POST",
        body: form,
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Could not rebuild rubrics.");
      listen(body.job_id);
    } catch (requestError) {
      setError(requestError.message);
      setRunning(false);
    }
  }

  async function verifyAgain() {
    if (!jobId) return;
    setRunning(true);
    setError("");
    setVerification(null);
    setStatus("Verifying again from the saved grades…");
    const form = new FormData();
    form.append("kb_id", kbId);
    try {
      const response = await fetch(`${API_URL}/api/jobs/${jobId}/verify`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Could not start verification.");
      listen(body.job_id);
    } catch (requestError) {
      setError(requestError.message);
      setRunning(false);
    }
  }

  async function decide(qid, awarded, reason) {
    setError("");
    try {
      const response = await fetch(`${API_URL}/api/jobs/${jobId}/decisions/${qid}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ awarded, reason }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Could not save your mark.");
      setEvaluation(body); // the scorecard with your mark in force
      setVerification((current) => ({
        ...current,
        decisions: { ...current.decisions, [qid]: { awarded, reason } },
      }));
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  async function clearDecision(qid) {
    setError("");
    try {
      const response = await fetch(`${API_URL}/api/jobs/${jobId}/decisions/${qid}`, { method: "DELETE" });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Could not undo your mark.");
      setEvaluation(body);
      setVerification((current) => {
        const { [qid]: removed, ...rest } = current.decisions;
        return { ...current, decisions: rest };
      });
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  async function openPrevious(id) {
    if (!id) return;
    setError("");
    setJobId(id);
    resetGrading();
    setMatched("");
    const response = await fetch(`${API_URL}/api/jobs/${id}/evaluation`);
    if (response.ok) {
      const data = await response.json();
      setEvaluation(data);
      setExamId(data.exam_id || "");
      setTab("scorecard");
      setStatus("Loaded a saved evaluation.");
      fetch(`${API_URL}/api/jobs/${id}/verification`)
        .then((r) => (r.ok ? r.json() : null))
        .then((v) => v && setVerification(v))
        .catch(() => {});
    } else {
      setStatus("That job has a saved mapping but no grades yet. Use Re-grade.");
    }
  }

  const hasPages = pages.question.length > 0 || pages.answer.length > 0;
  const showGrades = evaluation || live.length > 0;
  const reviewOpen = verification
    ? verification.script.review_queue.filter((qid) => !verification.decisions?.[qid]).length
    : 0;
  const tabs = [
    ["scorecard", "Scorecard", showGrades],
    ["review", reviewOpen ? `Review (${reviewOpen})` : "Review", Boolean(verification)],
    ["rubrics", "Rubrics", Boolean(examId)],
    ["mapping", "Mapping", Boolean(matched)],
    ["pages", "Source pages", hasPages],
  ].filter(([, , visible]) => visible);
  const activeTab = tabs.some(([id]) => id === tab) ? tab : tabs[0]?.[0];

  return (
    <main className="shell">
      <section className="controls">
        <div className="control-main">
          <div className="file-grid three">
            <FilePicker label="1 · Question paper" file={questionFile} onChange={setQuestionFile} />
            <FilePicker label="2 · Answer booklet" file={answerFile} onChange={setAnswerFile} />
            <FilePicker
              label="3 · Marking scheme"
              optional
              file={keyFile}
              onChange={setKeyFile}
              accept=".txt,.md,.pdf,application/pdf,text/plain"
              empty="Choose the key (.txt or .pdf)"
            />
          </div>
          <div className="options">
            <label className="check">
              <input type="checkbox" checked={grade} onChange={(event) => setGrade(event.target.checked)} />
              Grade after mapping
            </label>
            <label className="check">
              <input type="checkbox" checked={verify} disabled={!grade} onChange={(event) => setVerify(event.target.checked)} />
              Verify with a second model
            </label>
            <label>
              Textbooks
              <select value={kbId} onChange={(event) => setKbId(event.target.value)}>
                <option value="">None</option>
                {kbs.map((kb) => (
                  <option key={kb.kb_id} value={kb.kb_id}>
                    {kb.kb_id} · {kb.books.map((b) => b.cite).join(" + ")} · {kb.chunks} passages
                  </option>
                ))}
              </select>
            </label>
            <label>
              Pass mark
              <input
                className="pass-mark"
                type="number"
                min="0"
                step="0.5"
                value={passMark}
                placeholder="optional"
                onChange={(event) => setPassMark(event.target.value)}
              />
            </label>
            {previous.length > 0 && (
              <label>
                Earlier jobs
                <select value="" onChange={(event) => openPrevious(event.target.value)}>
                  <option value="">Open a saved job…</option>
                  {previous.map((job) => (
                    <option key={job.job_id} value={job.job_id}>
                      {new Date(job.modified * 1000).toLocaleString()} · {job.job_id.slice(0, 8)}
                      {job.totals ? ` · ${fmt(job.totals.overall)}/${fmt(job.totals.max)}` : job.has_items ? " · mapped" : ""}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        </div>
        <button
          className="primary"
          disabled={!questionFile || !answerFile || running}
          onClick={startMapping}
        >
          {running ? "Working…" : grade ? "Map and grade" : "Start QA mapping"}
        </button>
      </section>

      <section className="status-card">
        <div className="status-line">
          <span className={`pulse ${running ? "active" : ""}`} />
          {status}
        </div>
        <div className="document-progress">
          {["question", "answer"].map((document) => {
            const item = progress[document];
            const percentage = item.total ? (item.ready / item.total) * 100 : 0;
            return (
              <div className="progress-item" key={document}>
                <div className="progress-heading">
                  <span>{document === "question" ? "Questions" : "Answers"}</span>
                  <span>
                    {item.ready}/{item.total || "–"}
                    {item.active ? ` · page ${item.active}` : ""}
                  </span>
                </div>
                <div className="progress">
                  <span style={{ width: `${percentage}%` }} />
                </div>
              </div>
            );
          })}
          {verifyProgress && (
            <div className="progress-item">
              <div className="progress-heading">
                <span>Verification</span>
                <span>
                  {verifyProgress.index}/{verifyProgress.total}
                </span>
              </div>
              <div className="progress">
                <span style={{ width: `${(verifyProgress.index / verifyProgress.total) * 100}%` }} />
              </div>
            </div>
          )}
          {rubricProgress && (
            <div className="progress-item">
              <div className="progress-heading">
                <span>Rubrics</span>
                <span>
                  {rubricProgress.index}/{rubricProgress.total}
                </span>
              </div>
              <div className="progress">
                <span style={{ width: `${(rubricProgress.index / rubricProgress.total) * 100}%` }} />
              </div>
            </div>
          )}
        </div>
        {error && <div className="error">{error}</div>}
      </section>

      {tabs.length > 0 && (
        <nav className="tabs">
          {tabs.map(([id, label]) => (
            <button key={id} className={activeTab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      )}

      {activeTab === "scorecard" && evaluation && (
        <VerifyStrip
          verification={verification}
          progress={verifyProgress}
          running={running}
          onVerify={jobId ? verifyAgain : null}
          onOpenReview={() => setTab("review")}
        />
      )}
      {activeTab === "scorecard" && showGrades && (
        <Scorecard evaluation={evaluation} live={live} jobId={jobId} onRegrade={regrade} busy={running} />
      )}
      {activeTab === "review" && verification && (
        <ReviewPanel
          verification={verification}
          jobId={jobId}
          onDecide={decide}
          onClear={clearDecision}
          busy={running}
        />
      )}
      {activeTab === "rubrics" && examId && (
        <RubricReview
          examId={examId}
          onRegrade={regrade}
          onRebuild={rebuildRubrics}
          refreshKey={rubricRefresh}
          busy={running}
        />
      )}
      {activeTab === "mapping" && matched && <MappingResults markdown={matched} />}

      {activeTab === "pages" && hasPages && (
        <section className="source-section">
          <div className="source-sections">
            {["question", "answer"].map((document) => (
              <div className="source-section-group" key={document}>
                <h3>{document === "question" ? "1. Question paper" : "2. Answer booklet"}</h3>
                <div className="source-pages">
                  {pages[document].map((page) => (
                    <article className="page-card" key={`${document}-${page.page}`}>
                      <div className="page-image">
                        <img src={page.image} alt={`${document} page ${page.page}`} />
                      </div>
                      <div className="transcription">
                        <div className="transcription-inner">
                          <div className="card-heading">
                            Page {page.page}
                            <span className="ready">OCR READY</span>
                          </div>
                          <pre>{page.transcription}</pre>
                        </div>
                      </div>
                    </article>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {tabs.length === 0 && (
        <div className="empty">
          <strong>Your results will appear here.</strong>
          <span>
            Add a marking scheme to also get marks per question, with the evidence for each mark.
          </span>
        </div>
      )}
    </main>
  );
}
