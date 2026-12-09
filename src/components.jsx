import { useEffect, useState } from "react";
import { API_URL } from "./api.js";

// What each flag means, shown as a tooltip. "warn" flags want a human look.
export const FLAGS = {
  unverified_quote: ["warn", "The model's quote could not be found in the student's answer, so credit was reduced."],
  ocr_uncertain: ["warn", "Many words in this answer were unreadable to the OCR."],
  mapping_uncertain: ["warn", "The answer may have been matched to the wrong question."],
  low_evidence: ["warn", "No textbook passage supported this rubric."],
  decision_table_incomplete: ["warn", "The decision table is missing rules."],
  or_mixed: ["warn", "Parts were answered from both sides of an OR choice."],
  boundary: ["warn", "The total is within 0.5 marks of a pass mark."],
  no_rubric: ["warn", "No rubric exists for this question, so it was not graded."],
  grading_failed: ["warn", "The grading model failed on this question."],
  long_answer_truncated: ["warn", "The answer was very long; the model saw only the first part."],
  alternative_credit: ["info", "Credit was given for a correct point backed by the textbook rather than the key."],
  unsourced_alternative: ["info", "A reasonable point the key does not list earned half credit; no textbook passage backs it."],
  capped_by_structure: ["info", "A code check limited a criterion (for example an incomplete table)."],
  items_rechecked: ["info", "A second, narrower check looked for listed items."],
  items_recovered: ["info", "Listed items were recovered from the model's quote."],
  diagram_question: ["info", "A diagram or table question: review it next to the page image."],
  diagram_credited: ["warn", "A drawn diagram was detected, so its parts were credited without being read. Check the diagram."],
};

export function Flag({ name }) {
  const [kind, text] = FLAGS[name] || ["info", name];
  return (
    <span className={`flag flag-${kind}`} title={text}>
      {name.replaceAll("_", " ")}
    </span>
  );
}

export const fmt = (value) =>
  value === null || value === undefined
    ? "–"
    : Number.isInteger(value)
      ? String(value)
      : String(Math.round(value * 100) / 100);

export function FilePicker({ label, file, onChange, accept = "application/pdf", empty = "Choose a PDF", optional }) {
  return (
    <label className="file-picker">
      <span className="file-label">
        {label}
        {optional && <em> · optional</em>}
      </span>
      <span className="file-name">{file ? file.name : empty}</span>
      <span className="file-meta">
        {file
          ? `${(file.size / 1024 / 1024).toFixed(2)} MB`
          : "Drag and drop or browse"}
      </span>
      <input
        type="file"
        accept={accept}
        onChange={(event) => onChange(event.target.files[0] || null)}
      />
    </label>
  );
}

export function parseMapping(markdown) {
  return markdown
    .split(/^##\s*Question\s+/im)
    .slice(1)
    .map((chunk) => {
      const [head, ...rest] = chunk.split(/\*\*Answer:?\*\*:?/i);
      const lines = head.split("\n");
      return {
        number: lines[0].trim().replace(/[:.]$/, ""),
        question: lines.slice(1).join("\n").trim(),
        answer: rest.join("**Answer:**").trim(),
      };
    });
}

function formatMarkdown(items) {
  return (
    "# Questions and Answers\n\n" +
    items
      .map(
        (item) =>
          `## Question ${item.number}\n\n> ${item.question.replace(/\n/g, "\n> ")}\n\n**Answer**\n\n${item.answer}\n`,
      )
      .join("\n---\n\n")
  );
}

export function MappingResults({ markdown }) {
  const items = parseMapping(markdown);

  function downloadMapping() {
    const text = items.length ? formatMarkdown(items) : markdown;
    const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "qa-mapping.md";
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <section className="mapping-panel">
      <div className="mapping-header">
        <div>
          <h2>Questions and matched answers</h2>
        </div>
        <div className="mapping-actions">
          <button className="download-button" onClick={downloadMapping}>
            Download .md
          </button>
        </div>
      </div>

      {items.length ? (
        <div className="qa-list">
          {items.map((item, index) => (
            <article className="qa-item" key={`${item.number}-${index}`}>
              <div className="qa-question">
                <span className="qa-number">Q{item.number}</span>
                <p>{item.question}</p>
              </div>
              <div className="qa-answer">
                <span className="qa-label">Answer</span>
                <p>{item.answer}</p>
              </div>
            </article>
          ))}
        </div>
      ) : (
        <pre className="mapping-content">{markdown}</pre>
      )}
    </section>
  );
}

// ---------------------------------------------------------------- scorecard

export function CriterionDetail({ criterion }) {
  return (
    <li className="criterion">
      <div className="criterion-head">
        <span className={`verdict verdict-${criterion.verdict}`}>{criterion.verdict}</span>
        <span className="criterion-point">{criterion.point}</span>
        <span className="criterion-marks">
          {fmt(criterion.awarded)} / {fmt(criterion.marks)}
        </span>
      </div>
      {criterion.quote && <blockquote>“{criterion.quote}”</blockquote>}
      {(criterion.items || []).map((item) => (
        <div className="item-line" key={item.name}>
          ✓ <strong>{item.name}</strong>
          {item.origin === "alternative" && <span className="flag flag-info">textbook-backed</span>}
          {item.quote && <span className="item-quote"> “{item.quote}”</span>}
        </div>
      ))}
      {(criterion.rejected_items || []).map((item) => (
        <div className="item-line rejected" key={item.name}>
          ✗ {item.name} — {item.reason}
        </div>
      ))}
    </li>
  );
}

export function QuestionRow({ result }) {
  const [open, setOpen] = useState(false);
  const counted = result.counted !== false;
  const detail = result.status === "graded";
  return (
    <>
      <tr className={`q-row ${counted ? "" : "not-counted"}`} onClick={() => detail && setOpen(!open)}>
        <td className="q-id">{result.qid}</td>
        <td className="q-text">{result.question}</td>
        <td>
          <span className={`status status-${result.status}`}>{result.status.replaceAll("_", " ")}</span>
          {!counted && <span className="status status-skipped">not counted (OR)</span>}
        </td>
        <td className="q-marks">
          <strong>{fmt(result.awarded)}</strong> / {fmt(result.max_marks)}
          {result.mark_source && result.mark_source !== "grader" && (
            <small className={`mark-source mark-source-${result.mark_source}`}>
              {result.mark_source === "teacher" ? "your mark" : "verifier"} · grader gave {fmt(result.grader_awarded)}
            </small>
          )}
        </td>
        <td className="q-flags">
          {result.flags.map((flag) => (
            <Flag key={flag} name={flag} />
          ))}
        </td>
        <td className="q-toggle">{detail ? (open ? "▾" : "▸") : ""}</td>
      </tr>
      {open && (
        <tr className="q-detail">
          <td colSpan={6}>
            {result.justification && <p className="justification">{result.justification}</p>}
            <ul className="criteria">
              {result.criteria.map((criterion) => (
                <CriterionDetail key={criterion.id} criterion={criterion} />
              ))}
            </ul>
            {result.extra_credit?.length > 0 && (
              <p className="extra">
                Extra credit (+{fmt(result.extra_marks)}):{" "}
                {result.extra_credit.map((e) => e.point).join("; ")}
              </p>
            )}
            {result.evidence_sources?.length > 0 && (
              <p className="evidence">Textbook passages shown to the model: {result.evidence_sources.join(" · ")}</p>
            )}
          </td>
        </tr>
      )}
    </>
  );
}

export function Scorecard({ evaluation, live, jobId, onRegrade, busy }) {
  const questions = evaluation ? evaluation.questions : live;
  if (!questions.length) return null;
  const totals = evaluation?.totals;
  const parts = totals ? Object.entries(totals).filter(([key]) => !["overall", "max"].includes(key)) : [];
  const attention = questions.filter((q) => q.flags.some((f) => FLAGS[f]?.[0] === "warn")).length;

  async function downloadJson() {
    const response = await fetch(`${API_URL}/api/jobs/${jobId}/evaluation`);
    const blob = new Blob([JSON.stringify(await response.json(), null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `evaluation-${jobId.slice(0, 8)}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <section className="scorecard">
      <div className="mapping-header">
        <div>
          <h2>Scorecard</h2>
          {!evaluation && <p className="mapping-help">Grading… {questions.length} question(s) done so far.</p>}
        </div>
        {evaluation && jobId && (
          <div className="mapping-actions">
            <button className="download-button" onClick={downloadJson}>
              Download JSON
            </button>
            <a className="download-button" href={`${API_URL}/api/jobs/${jobId}/evaluation?format=csv`}>
              Download CSV
            </a>
            <button className="download-button" disabled={busy} onClick={onRegrade}>
              Re-grade
            </button>
          </div>
        )}
      </div>

      {totals && (
        <div className="totals">
          <div className="total-big">
            <span>{fmt(totals.overall)}</span>
            <small>/ {fmt(totals.max)}</small>
          </div>
          {parts.map(([part, value]) => (
            <div className="total-part" key={part}>
              Part {part}
              <strong>{fmt(value)}</strong>
            </div>
          ))}
          <div className="total-part">
            Need a look
            <strong>{attention}</strong>
          </div>
          {(evaluation.flags || []).map((flag) => (
            <Flag key={flag} name={flag} />
          ))}
        </div>
      )}

      {evaluation && Object.keys(evaluation.or_choices || {}).length > 0 && (
        <div className="or-choices">
          {Object.entries(evaluation.or_choices).map(([group, choice]) => (
            <span key={group} className="or-choice">
              {group.replace("B-", "")}: counted <strong>{choice.counted}</strong>
              {choice.both_answered && " (higher of both)"}
            </span>
          ))}
        </div>
      )}

      <div className="table-wrap">
        <table className="score-table">
          <thead>
            <tr>
              <th>Q</th>
              <th>Question</th>
              <th>Status</th>
              <th>Marks</th>
              <th>Flags</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {questions.map((result) => (
              <QuestionRow key={result.qid} result={result} />
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- rubric review

export function CriterionEditor({ criterion, onChange, onRemove }) {
  const isList = criterion.kind === "any_n";
  const set = (patch) => onChange({ ...criterion, ...patch });
  return (
    <div className="crit-edit">
      <textarea
        value={criterion.point}
        rows={2}
        onChange={(event) => set({ point: event.target.value })}
      />
      <div className="crit-fields">
        <span className="kind-chip">{isList ? "any N of a list" : "required point"}</span>
        {isList ? (
          <>
            <label>
              n
              <input
                type="number"
                min="1"
                value={criterion.n}
                onChange={(event) => set({ n: Number(event.target.value) })}
              />
            </label>
            <label>
              marks each
              <input
                type="number"
                step="0.25"
                min="0"
                value={criterion.marks_each}
                onChange={(event) => set({ marks_each: Number(event.target.value) })}
              />
            </label>
          </>
        ) : (
          <label>
            marks
            <input
              type="number"
              step="0.25"
              min="0"
              value={criterion.marks}
              onChange={(event) => set({ marks: Number(event.target.value) })}
            />
          </label>
        )}
        <button className="link-button" onClick={onRemove}>
          remove
        </button>
      </div>
      {isList && (
        <>
          <input
            className="accepted-input"
            value={criterion.accepted.join(", ")}
            placeholder="accepted items, comma separated"
            onChange={(event) =>
              set({ accepted: event.target.value.split(",").map((s) => s.trim()).filter(Boolean) })
            }
          />
          <label className="check">
            <input
              type="checkbox"
              checked={criterion.alternatives_allowed}
              onChange={(event) => set({ alternatives_allowed: event.target.checked })}
            />
            also accept other items supported by the textbook
          </label>
        </>
      )}
    </div>
  );
}

export function RubricCard({ rubric, examId, onSaved }) {
  const [criteria, setCriteria] = useState(rubric.criteria);
  const [message, setMessage] = useState("");
  const total = criteria.reduce(
    (sum, c) => sum + (c.kind === "any_n" ? c.n * c.marks_each : c.marks),
    0,
  );
  const balanced = Math.abs(total - rubric.max_marks) < 0.01;
  const dirty = JSON.stringify(criteria) !== JSON.stringify(rubric.criteria);

  async function save() {
    setMessage("Saving…");
    const body = criteria.map((c) => ({
      ...c,
      marks: c.kind === "any_n" ? c.n * c.marks_each : c.marks,
    }));
    const response = await fetch(
      `${API_URL}/api/exams/${examId}/rubrics/${encodeURIComponent(rubric.qid)}`,
      { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ criteria: body }) },
    );
    const data = await response.json();
    if (!response.ok) {
      setMessage(typeof data.detail === "string" ? data.detail : "Could not save.");
      return;
    }
    setMessage("Saved.");
    onSaved(data);
  }

  return (
    <article className={`rubric-card ${rubric.needs_review ? "needs-review" : ""}`}>
      <header>
        <strong>{rubric.qid}</strong>
        <span className="rubric-q">{rubric.question}</span>
        <span className="rubric-marks">{fmt(rubric.max_marks)} marks</span>
        <span className={`status status-${rubric.source === "key" ? "graded" : "no_rubric"}`}>{rubric.source}</span>
        {rubric.edited && <span className="flag flag-info">edited</span>}
        {rubric.flags.map((flag) => (
          <span key={flag} className="flag flag-warn" title={flag}>
            {flag.length > 28 ? `${flag.slice(0, 28)}…` : flag.replaceAll("_", " ")}
          </span>
        ))}
      </header>
      {criteria.map((criterion, index) => (
        <CriterionEditor
          key={criterion.id + index}
          criterion={criterion}
          onChange={(next) => setCriteria(criteria.map((c, i) => (i === index ? next : c)))}
          onRemove={() => setCriteria(criteria.filter((_, i) => i !== index))}
        />
      ))}
      <footer>
        <button
          className="link-button"
          onClick={() =>
            setCriteria([
              ...criteria,
              { id: `c${criteria.length + 1}`, kind: "all", point: "", n: 1, marks_each: 0, marks: 0, accepted: [], alternatives_allowed: false, source_ids: [] },
            ])
          }
        >
          + add point
        </button>
        <span className={balanced ? "sum ok" : "sum bad"}>
          {fmt(total)} / {fmt(rubric.max_marks)} marks
        </span>
        <button className="download-button" disabled={!dirty || !balanced} onClick={save}>
          Save
        </button>
        {message && <span className="save-message">{message}</span>}
      </footer>
    </article>
  );
}

export function RubricReview({ examId, onRegrade, onRebuild, refreshKey, busy }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [keyFile, setKeyFile] = useState(null);

  useEffect(() => {
    setData(null);
    setError("");
    fetch(`${API_URL}/api/exams/${examId}/rubrics`)
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || "No rubrics yet.");
        setData(body);
      })
      .catch((requestError) => setError(requestError.message));
  }, [examId, refreshKey]);

  function replace(updated) {
    setData((current) => ({
      ...current,
      rubrics: current.rubrics.map((r) => (r.qid === updated.qid ? updated : r)),
    }));
  }

  if (error) return <p className="mapping-help">{error}</p>;
  if (!data) return <p className="mapping-help">Loading rubrics…</p>;
  const review = data.rubrics.filter((r) => r.needs_review).length;
  return (
    <section className="rubrics">
      <div className="mapping-header">
        <div>
          <h2>Rubrics</h2>
          <p className="mapping-help">
            {data.rubrics.length} questions, {review} marked for review. Edit and save rubrics, or rebuild
            them from the marking scheme before re-grading.
          </p>
        </div>
        <div className="mapping-actions">
          <button className="download-button" disabled={busy} onClick={onRegrade}>
            Re-grade with these rubrics
          </button>
          <label>
            Marking scheme
            <input
              aria-label="Marking scheme to rebuild rubrics"
              type="file"
              accept=".pdf,.txt,.md,application/pdf,text/plain"
              onChange={(event) => setKeyFile(event.target.files?.[0] || null)}
            />
          </label>
          <button
            className="download-button"
            disabled={busy || !keyFile}
            onClick={() => onRebuild?.(keyFile)}
          >
            Rebuild rubrics
          </button>
        </div>
      </div>
      {data.alignment?.length === 0 && (
        <p className="mapping-help">
          No question-answer blocks were recognized in the key. Use headings like “Q1. …” and “Answer: …”;
          otherwise generated rubrics will rely on textbook evidence.
        </p>
      )}
      {data.rubrics.map((rubric) => (
        <RubricCard key={rubric.qid} rubric={rubric} examId={examId} onSaved={replace} />
      ))}
    </section>
  );
}
