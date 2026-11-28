import { useState } from "react";
import { API_URL } from "./api.js";
import { Flag, fmt } from "./components.jsx";

// The review screen for agent 4: the grader's mark and the verifier's mark side by side, the student's answer
// and its page images, and the teacher's decision. A decision overrides both marks; the originals are kept.

export const AGREEMENT = {
  agree: ["ok", "Grader and verifier agree"],
  minor: ["info", "Small difference between grader and verifier"],
  disputed: ["warn", "Grader and verifier disagree by a mark or more"],
  not_checked: ["info", "The verifier could not check this question"],
};

export function AgreementChip({ status }) {
  const [kind, text] = AGREEMENT[status] || ["info", status];
  return (
    <span className={`flag flag-${kind}`} title={text}>
      {status.replaceAll("_", " ")}
    </span>
  );
}

export function VerifyStrip({ verification, progress, running, onVerify, onOpenReview }) {
  if (progress && !verification) {
    return (
      <div className="verify-strip">
        Verifying with a second model… {progress.index}/{progress.total}
      </div>
    );
  }
  if (!verification) {
    return onVerify ? (
      <div className="verify-strip">
        This script has not been verified by a second model.{" "}
        <button className="link-button" disabled={running} onClick={onVerify}>
          Verify now
        </button>
      </div>
    ) : null;
  }
  const { script, model } = verification;
  const open = script.review_queue.filter((qid) => !verification.decisions?.[qid]).length;
  return (
    <div className="verify-strip">
      <span>
        Checked by <strong>{model}</strong>
      </span>
      <span>
        Confidence <strong>{script.confidence === null ? "–" : `${Math.round(script.confidence * 100)}%`}</strong>
      </span>
      <span>
        {open === 0 ? (
          <strong>Nothing left to review</strong>
        ) : (
          <>
            <strong>{open}</strong> {open === 1 ? "question needs" : "questions need"} your review{" "}
            <button className="link-button" onClick={onOpenReview}>
              Open review
            </button>
          </>
        )}
      </span>
      {onVerify && (
        <button className="link-button" disabled={running} onClick={onVerify}>
          Verify again
        </button>
      )}
    </div>
  );
}

function Verdicts({ criteria }) {
  if (!criteria?.length) return null;
  return (
    <ul className="criteria">
      {criteria.map((c) => (
        <li className="criterion" key={c.id}>
          <div className="criterion-head">
            <span className={`verdict verdict-${c.verdict}`}>{c.verdict}</span>
            <span className="criterion-point">{c.id}</span>
            <span className="criterion-marks">{fmt(c.awarded)}</span>
          </div>
          {c.quote && <div className="quote">“{c.quote}”</div>}
        </li>
      ))}
    </ul>
  );
}

export function ReviewCard({ entry, decision, jobId, onDecide, onClear, busy }) {
  const [custom, setCustom] = useState("");
  const [reason, setReason] = useState("");
  const [showAnswer, setShowAnswer] = useState(false);
  const pages = [...new Set([...(entry.answer_pages || []), ...(entry.vision?.pages || [])])];
  const verifier = entry.verifier_awarded;
  const decide = (awarded) => onDecide(entry.qid, awarded, reason);
  const customValue = Number(custom);
  const customOk = custom !== "" && customValue >= 0 && customValue <= entry.max_marks && customValue * 2 === Math.round(customValue * 2);

  return (
    <article className={`review-card ${decision ? "decided" : ""}`}>
      <header>
        <span className="q-id">{entry.qid}</span>
        <span className="review-question">{entry.question}</span>
        <AgreementChip status={entry.agreement} />
      </header>

      {entry.reasons.length > 0 && (
        <ul className="review-reasons">
          {entry.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}

      <div className="review-columns">
        <section>
          <h4>
            Grader <strong>{fmt(entry.primary_awarded)}</strong> / {fmt(entry.max_marks)}
          </h4>
          {entry.grader_justification && <p className="justification">{entry.grader_justification}</p>}
          <div className="q-flags">
            {entry.grader_flags.map((f) => (
              <Flag key={f} name={f} />
            ))}
          </div>
        </section>
        <section>
          <h4>
            Verifier {verifier === null || verifier === undefined ? "–" : <strong>{fmt(verifier)}</strong>} /{" "}
            {fmt(entry.max_marks)}
          </h4>
          {entry.regrade?.justification && <p className="justification">{entry.regrade.justification}</p>}
          <Verdicts criteria={entry.regrade?.criteria} />
        </section>
      </div>

      {entry.vision?.checked && (
        <p className="vision-note">
          Page image: {entry.vision.drawn ? "a diagram is drawn" : "no diagram is drawn"}
          {entry.vision.awarded !== undefined && <> · scores {fmt(entry.vision.awarded)} with the image</>}
          {entry.vision.note ? ` · ${entry.vision.note}` : ""}
        </p>
      )}

      <div className="review-answer">
        <button className="link-button" onClick={() => setShowAnswer(!showAnswer)}>
          {showAnswer ? "Hide" : "Show"} the student's answer
        </button>
        {showAnswer && <pre>{entry.answer || "(no answer)"}</pre>}
        {pages.length > 0 && (
          <div className="review-pages">
            {pages.map((n) => (
              <a key={n} href={`${API_URL}/api/jobs/${jobId}/pages/${n}`} target="_blank" rel="noreferrer">
                <img src={`${API_URL}/api/jobs/${jobId}/pages/${n}`} alt={`booklet page ${n}`} loading="lazy" />
                <span>Page {n}</span>
              </a>
            ))}
          </div>
        )}
      </div>

      {decision ? (
        <footer className="review-decision">
          <span>
            Your mark: <strong>{fmt(decision.awarded)}</strong>
            {decision.reason ? ` · ${decision.reason}` : ""}
          </span>
          <button className="link-button" disabled={busy} onClick={() => onClear(entry.qid)}>
            Undo
          </button>
        </footer>
      ) : (
        <footer className="review-actions">
          <input
            className="reason"
            placeholder="Reason (optional)"
            value={reason}
            onChange={(event) => setReason(event.target.value)}
          />
          <button disabled={busy} onClick={() => decide(entry.primary_awarded)}>
            Keep grader's {fmt(entry.primary_awarded)}
          </button>
          {verifier !== null && verifier !== undefined && (
            <button disabled={busy} onClick={() => decide(verifier)}>
              Use verifier's {fmt(verifier)}
            </button>
          )}
          <input
            className="custom-mark"
            type="number"
            min="0"
            max={entry.max_marks}
            step="0.5"
            placeholder="Other"
            value={custom}
            onChange={(event) => setCustom(event.target.value)}
          />
          <button disabled={busy || !customOk} onClick={() => decide(customValue)}>
            Set mark
          </button>
        </footer>
      )}
    </article>
  );
}

export function ReviewPanel({ verification, jobId, onDecide, onClear, busy }) {
  const decisions = verification.decisions || {};
  const byQid = Object.fromEntries(verification.questions.map((q) => [q.qid, q]));
  const queue = verification.script.review_queue.map((qid) => byQid[qid]).filter(Boolean);
  const open = queue.filter((q) => !decisions[q.qid]);
  const done = queue.filter((q) => decisions[q.qid]);
  const agreed = verification.questions.filter((q) => !q.needs_review);

  return (
    <section className="review-panel">
      <div className="mapping-header">
        <div>
          <h2>Needs review</h2>
          <p className="mapping-help">
            A second model re-graded every answer without seeing the first marks. These are the questions where it
            disagrees. Your mark overrides both; the originals are kept.
          </p>
        </div>
      </div>

      {queue.length === 0 && <p className="mapping-help">Nothing to review: the two models agree on every question.</p>}
      {[...open, ...done].map((entry) => (
        <ReviewCard
          key={entry.qid}
          entry={entry}
          decision={decisions[entry.qid]}
          jobId={jobId}
          onDecide={onDecide}
          onClear={onClear}
          busy={busy}
        />
      ))}

      {agreed.length > 0 && (
        <details className="review-agreed">
          <summary>Both models agree on {agreed.length} question(s)</summary>
          <table className="score-table">
            <thead>
              <tr>
                <th>Q</th>
                <th>Grader</th>
                <th>Verifier</th>
              </tr>
            </thead>
            <tbody>
              {agreed.map((q) => (
                <tr key={q.qid}>
                  <td className="q-id">{q.qid}</td>
                  <td>{fmt(q.primary_awarded)}</td>
                  <td>{fmt(q.verifier_awarded)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}
