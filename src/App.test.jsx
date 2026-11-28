import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import App from "./App.jsx";
import evaluation from "./__fixtures__/evaluation_mixed.json";
import rubrics from "./__fixtures__/rubrics.json";
import verificationFixture from "./__fixtures__/verification.json";

// A stand-in for the browser's EventSource: the test pushes server events by hand.
class FakeEventSource {
  static instances = [];
  constructor(url) {
    this.url = url;
    this.listeners = {};
    this.closed = false;
    FakeEventSource.instances.push(this);
  }
  addEventListener(name, handler) {
    (this.listeners[name] ||= []).push(handler);
  }
  close() {
    this.closed = true;
  }
  emit(name, data) {
    act(() => (this.listeners[name] || []).forEach((handler) => handler({ data: JSON.stringify(data) })));
  }
}

const KBS = [{ kb_id: "se-kb", chunks: 1925, created: "", books: [{ cite: "Sommerville 9e" }, { cite: "Ghezzi et al. 2e" }] }];
let calls;

function respond(body, ok = true) {
  return Promise.resolve({ ok, json: () => Promise.resolve(body) });
}

function mockServer(extra = {}) {
  calls = [];
  vi.spyOn(globalThis, "fetch").mockImplementation((url, options = {}) => {
    calls.push({ url, options });
    const path = url.replace("http://localhost:8000", "");
    if (extra[path]) return extra[path](options);
    if (path === "/api/knowledge-bases") return respond(KBS);
    if (path === "/api/jobs" && !options.method) return respond([]);
    if (path === "/api/jobs" && options.method === "POST") return respond({ job_id: "job-1111-aaaa" });
    if (path.endsWith("/evaluate")) return respond({ job_id: "job-2222-bbbb", source_job: "job-1111-aaaa" });
    return respond({ detail: `unmocked ${path}` }, false);
  });
}

const pdf = (name) => new File(["%PDF-1.4"], name, { type: "application/pdf" });

function chooseFiles(container, { key = true } = {}) {
  const inputs = container.querySelectorAll('input[type="file"]');
  fireEvent.change(inputs[0], { target: { files: [pdf("paper.pdf")] } });
  fireEvent.change(inputs[1], { target: { files: [pdf("booklet.pdf")] } });
  if (key) fireEvent.change(inputs[2], { target: { files: [new File(["Q1. x"], "Key.txt", { type: "text/plain" })] } });
}

const stream = () => FakeEventSource.instances.at(-1);

beforeEach(() => {
  FakeEventSource.instances = [];
  globalThis.EventSource = FakeEventSource;
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("App", () => {
  it("offers the textbook knowledge bases and keeps the button off until both PDFs are chosen", async () => {
    mockServer();
    const { container } = render(<App />);
    await waitFor(() => expect(screen.getByText(/se-kb · Sommerville 9e \+ Ghezzi et al\. 2e · 1925 passages/)).toBeTruthy());
    expect(screen.getByText("Map and grade").disabled).toBe(true);
    chooseFiles(container, { key: false });
    expect(screen.getByText("Map and grade").disabled).toBe(false);
    expect(screen.getByText(/3 · Marking scheme/).textContent).toContain("optional");
  });

  it("sends the key, the textbook choice and the pass mark with the job", async () => {
    mockServer();
    const { container } = render(<App />);
    await waitFor(() => expect(container.querySelector("select").value).toBe("se-kb"));
    chooseFiles(container);
    fireEvent.change(container.querySelector(".pass-mark"), { target: { value: "12" } });
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const post = calls.find((c) => c.options.method === "POST");
    const form = post.options.body;
    expect(form.get("key_file").name).toBe("Key.txt");
    expect(form.get("kb_id")).toBe("se-kb");
    expect(form.get("grade")).toBe("true");
    expect(form.get("boundary_marks")).toBe("12");
    expect(stream().url).toBe("http://localhost:8000/api/jobs/job-1111-aaaa/events");
  });

  it("follows a whole job: pages, mapping, rubrics, live grades, scorecard", async () => {
    mockServer();
    const { container } = render(<App />);
    await waitFor(() => expect(container.querySelector("select").value).toBe("se-kb"));
    chooseFiles(container);
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = stream();

    es.emit("page_count", { document: "question", total: 1 });
    es.emit("page_started", { document: "question", page: 1, total: 1 });
    expect(screen.getByText("Transcribing question page 1 of 1…")).toBeTruthy();
    es.emit("page_result", { document: "question", page: 1, total: 1, image: "data:image/png;base64,AAAA", transcription: "PART-A ..." });
    es.emit("matched", { markdown: "## Question a\nWhat?\n**Answer:** x", question_text: "", answer_text: "" });
    es.emit("items_parsed", { exam_id: "feb4460eaf88", items: [] });
    es.emit("rubric_ready", { rubric: rubrics.rubrics[0], index: 3, total: 15 });
    expect(screen.getByText("Building rubrics… 3/15")).toBeTruthy();
    expect(screen.getByText("3/15")).toBeTruthy();

    es.emit("question_graded", { result: evaluation.questions[0], index: 1, total: 15 });
    es.emit("question_graded", { result: evaluation.questions[1], index: 2, total: 15 });
    expect(screen.getByText("Grading… 2/15")).toBeTruthy();
    expect(container.querySelectorAll("tr.q-row")).toHaveLength(2); // live partial scorecard
    expect(screen.queryByText("Download CSV")).toBeNull();

    es.emit("scorecard", { evaluation });
    es.emit("complete", { message: "Evaluation complete." });
    expect(container.querySelectorAll("tr.q-row")).toHaveLength(15);
    expect(container.querySelector(".total-big span").textContent).toBe("15.5");
    expect(screen.getByText("Evaluation complete.")).toBeTruthy();
    expect(es.closed).toBe(true);
    expect(screen.getByText("Map and grade").disabled).toBe(false);

    const tabs = [...container.querySelectorAll(".tab")].map((t) => t.textContent);
    expect(tabs).toEqual(["Scorecard", "Rubrics", "Mapping", "Source pages"]);
    fireEvent.click(screen.getByText("Mapping"));
    expect(container.querySelector(".qa-list").textContent).toContain("What?");
    fireEvent.click(screen.getByText("Source pages"));
    expect(screen.getByAltText("question page 1")).toBeTruthy();
  });

  it("shows a job error and lets the user try again", async () => {
    mockServer();
    const { container } = render(<App />);
    chooseFiles(container, { key: false });
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    stream().emit("job_error", { message: "Grading failed: model crashed" });
    expect(screen.getByText("Grading failed: model crashed")).toBeTruthy();
    expect(screen.getByText("Map and grade").disabled).toBe(false);
  });

  it("shows the server's message when a job cannot start", async () => {
    mockServer({ "/api/jobs": (options) => (options.method === "POST" ? respond({ detail: "The question paper must be a PDF file." }, false) : respond([])) });
    const { container } = render(<App />);
    chooseFiles(container, { key: false });
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(screen.getByText("The question paper must be a PDF file.")).toBeTruthy());
    expect(FakeEventSource.instances).toHaveLength(0);
  });

  it("re-grades from the saved mapping and swaps in the new scorecard", async () => {
    mockServer();
    const { container } = render(<App />);
    chooseFiles(container);
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    stream().emit("scorecard", { evaluation });
    stream().emit("complete", { message: "Evaluation complete." });

    fireEvent.click(screen.getByText("Re-grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    const call = calls.find((c) => c.url.endsWith("/api/jobs/job-1111-aaaa/evaluate"));
    expect(call.options.method).toBe("POST");
    expect(FakeEventSource.instances[0].closed).toBe(true);
    expect(stream().url).toContain("/api/jobs/job-2222-bbbb/events");
    expect(container.querySelectorAll("tr.q-row")).toHaveLength(0); // old card cleared while grading

    const better = { ...evaluation, totals: { ...evaluation.totals, overall: 21 } };
    stream().emit("scorecard", { evaluation: better });
    expect(container.querySelector(".total-big span").textContent).toBe("21");
  });

  it("opens an earlier job and shows its saved scorecard", async () => {
    mockServer({
      "/api/jobs": (options) =>
        options.method === "POST"
          ? respond({ job_id: "x" })
          : respond([{ job_id: "oldjob99-1234", modified: 1700000000, has_items: true, has_evaluation: true, totals: { overall: 15.5, max: 30 } }]),
      "/api/jobs/oldjob99-1234/evaluation": () => respond(evaluation),
    });
    const { container } = render(<App />);
    const select = await waitFor(() => {
      const found = [...container.querySelectorAll("select")].find((s) => s.textContent.includes("oldjob99"));
      expect(found).toBeTruthy();
      return found;
    });
    expect(select.textContent).toContain("15.5/30");
    fireEvent.change(select, { target: { value: "oldjob99-1234" } });
    await waitFor(() => expect(container.querySelectorAll("tr.q-row")).toHaveLength(15));
    expect(screen.getByText("Loaded a saved evaluation.")).toBeTruthy();
    expect(screen.getByText("Rubrics")).toBeTruthy(); // the exam id came from the saved evaluation
  });

  it("explains an earlier job that was mapped but never graded", async () => {
    mockServer({
      "/api/jobs": () => respond([{ job_id: "mapped-only-1", modified: 1700000000, has_items: true, has_evaluation: false }]),
      "/api/jobs/mapped-only-1/evaluation": () => respond({ detail: "This job has not been graded yet." }, false),
    });
    const { container } = render(<App />);
    const select = await waitFor(() => {
      const found = [...container.querySelectorAll("select")].find((s) => s.textContent.includes("mapped-o"));
      expect(found).toBeTruthy();
      return found;
    });
    fireEvent.change(select, { target: { value: "mapped-only-1" } });
    await waitFor(() => expect(screen.getByText(/mapping but no grades yet/)).toBeTruthy());
  });
});


describe("App: verification and review", () => {
  const withMark = (qid, awarded, source = "teacher") => ({
    ...evaluation,
    questions: evaluation.questions.map((q) =>
      q.qid === qid ? { ...q, awarded, grader_awarded: q.awarded, mark_source: source } : q,
    ),
    totals: { ...evaluation.totals, overall: evaluation.totals.overall + (awarded - evaluation.questions.find((q) => q.qid === qid).awarded) },
  });

  it("verifies after the scorecard, opens the review tab and applies a teacher's mark", async () => {
    const decided = withMark("A-b", 2);
    mockServer({
      "/api/jobs/job-1111-aaaa/decisions/A-b": (options) =>
        options.method === "DELETE" ? respond(evaluation) : respond(decided),
    });
    const { container } = render(<App />);
    await waitFor(() => expect(container.querySelector("select").value).toBe("se-kb"));
    chooseFiles(container);
    expect(screen.getByLabelText(/Verify with a second model/).checked).toBe(true);
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    expect(calls.find((c) => c.options.method === "POST").options.body.get("verify")).toBe("true");
    const es = stream();

    es.emit("scorecard", { evaluation });
    es.emit("verification_started", { total: 3, model: "gemma3:4b", policy: "flag_only" });
    expect(screen.getByText("Verifying with gemma3:4b…")).toBeTruthy();
    es.emit("question_verified", { qid: "A-b", index: 1, total: 3, agreement: "disputed", grader_awarded: 0, verifier_awarded: 2, delta: 2 });
    expect(screen.getByText("Verifying… 1/3")).toBeTruthy();
    expect(screen.getByText(/Verifying with a second model… 1\/3/)).toBeTruthy();
    es.emit("verification_done", { verification: verificationFixture });
    es.emit("complete", { message: "Evaluation complete." });

    const tabs = [...container.querySelectorAll(".tab")].map((t) => t.textContent);
    expect(tabs).toEqual(["Scorecard", "Review (2)"]);
    expect(tabs[1]).toBe("Review (2)");
    expect(screen.getByText(/questions need/).textContent).toContain("2"); // the strip on the scorecard

    fireEvent.click(screen.getByText("Review (2)"));
    const card = container.querySelector(".review-card");
    expect(card.querySelector(".q-id").textContent).toBe("A-b");
    fireEvent.change(within(card).getByPlaceholderText("Reason (optional)"), { target: { value: "answer is right" } });
    fireEvent.click(within(card).getByText("Use verifier's 2"));

    await waitFor(() => expect(container.querySelector(".tab.active").textContent).toBe("Review (1)"));
    const put = calls.find((c) => c.options.method === "PUT");
    expect(put.url).toBe("http://localhost:8000/api/jobs/job-1111-aaaa/decisions/A-b");
    expect(JSON.parse(put.options.body)).toEqual({ awarded: 2, reason: "answer is right" });
    expect(container.querySelector(".review-card.decided").textContent).toContain("Your mark: 2 · answer is right");

    fireEvent.click(screen.getByText("Scorecard"));
    expect(container.querySelector(".total-big span").textContent).toBe("17.5"); // 15.5 + 2
    const row = screen.getByText("A-b", { selector: "td.q-id" }).closest("tr");
    expect(row.textContent).toContain("your mark · grader gave 0");

    fireEvent.click(screen.getByText("Review (1)"));
    fireEvent.click(screen.getByText("Undo"));
    await waitFor(() => expect(container.querySelector(".tab.active").textContent).toBe("Review (2)"));
    fireEvent.click(screen.getByText("Scorecard"));
    expect(container.querySelector(".total-big span").textContent).toBe("15.5");
  });

  it("can switch verification off for a job", async () => {
    mockServer();
    const { container } = render(<App />);
    chooseFiles(container);
    fireEvent.click(screen.getByLabelText(/Verify with a second model/));
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    expect(calls.find((c) => c.options.method === "POST").options.body.get("verify")).toBe("false");
  });

  it("loads the saved verification with a saved job, and can verify one that has none", async () => {
    mockServer({
      "/api/jobs": (options) =>
        options.method ? respond({}) : respond([{ job_id: "oldjob99-1234", modified: 1700000000, has_items: true, has_evaluation: true }]),
      "/api/jobs/oldjob99-1234/evaluation": () => respond(evaluation),
      "/api/jobs/oldjob99-1234/verification": () => respond({ ...verificationFixture, decisions: { "A-b": { awarded: 1, reason: "x" } } }),
    });
    const { container } = render(<App />);
    const select = await waitFor(() => {
      const found = [...container.querySelectorAll("select")].find((s) => s.textContent.includes("oldjob99"));
      expect(found).toBeTruthy();
      return found;
    });
    fireEvent.change(select, { target: { value: "oldjob99-1234" } });
    await waitFor(() => expect(screen.getByText("Review (1)")).toBeTruthy()); // one decision already made
  });

  it("starts a new verification of a saved job from the strip", async () => {
    mockServer({
      "/api/jobs/job-1111-aaaa/verify": () => respond({ job_id: "job-3333-ccc", source_job: "job-1111-aaaa" }),
    });
    const { container } = render(<App />);
    chooseFiles(container);
    fireEvent.click(screen.getByText("Map and grade"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    stream().emit("scorecard", { evaluation });
    stream().emit("complete", { message: "Evaluation complete." });
    fireEvent.click(screen.getByText("Verify now"));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    expect(FakeEventSource.instances[1].url).toBe("http://localhost:8000/api/jobs/job-3333-ccc/events");
    expect(calls.some((c) => c.url.endsWith("/verify") && c.options.method === "POST")).toBe(true);
  });
});
