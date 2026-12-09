import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { Flag, MappingResults, RubricReview, Scorecard, parseMapping } from "./components.jsx";
import evaluation from "./__fixtures__/evaluation_mixed.json";
import rubrics from "./__fixtures__/rubrics.json";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const rowOf = (qid) => screen.getByText(qid, { selector: "td.q-id" }).closest("tr");

describe("Scorecard (real graded output)", () => {
  it("shows the totals, part totals and the OR choices", () => {
    const { container } = render(<Scorecard evaluation={evaluation} jobId="abcdef12-0000" onRegrade={() => {}} />);
    expect(container.querySelector(".total-big span").textContent).toBe("15.5");
    expect(container.querySelector(".total-big small").textContent).toContain("30");
    expect(screen.getByText("Part A")).toBeTruthy();
    expect(container.querySelectorAll("tr.q-row")).toHaveLength(15);
    const choices = container.querySelector(".or-choices").textContent;
    expect(choices).toContain("UNIT-I");
    expect(choices).toContain("B-2");
    expect(choices).toContain("higher of both");
  });

  it("marks the OR side that did not count and shows flags with tooltips", () => {
    const { container } = render(<Scorecard evaluation={evaluation} jobId="abcdef12-0000" onRegrade={() => {}} />);
    const notCounted = rowOf("B-1a");
    expect(notCounted.className).toContain("not-counted");
    expect(within(notCounted).getByText(/not counted/i)).toBeTruthy();
    expect(rowOf("B-2b").className).not.toContain("not-counted");
    const flag = within(rowOf("B-3b")).getByText("decision table incomplete");
    expect(flag.getAttribute("title")).toMatch(/missing rules/i);
    expect(container.querySelectorAll(".flag-warn").length).toBeGreaterThan(0);
  });

  it("expands a graded question to show criteria, quotes and listed items", () => {
    render(<Scorecard evaluation={evaluation} jobId="abcdef12-0000" onRegrade={() => {}} />);
    expect(screen.queryByText(/Textbook passages shown to the model/)).toBeNull();
    fireEvent.click(rowOf("A-a"));
    expect(screen.getByText(/Textbook passages shown to the model/)).toBeTruthy();
    expect(screen.getAllByText("Efficiency").length).toBeGreaterThan(0);
    expect(screen.getByText("Usability")).toBeTruthy();
    expect(screen.getAllByText("textbook-backed").length).toBe(2);
    fireEvent.click(rowOf("A-a"));
    expect(screen.queryByText(/Textbook passages shown to the model/)).toBeNull();
  });

  it("does not offer a detail view for questions that were not attempted", () => {
    render(<Scorecard evaluation={evaluation} jobId="abcdef12-0000" onRegrade={() => {}} />);
    fireEvent.click(rowOf("A-e"));
    expect(document.querySelector("tr.q-detail")).toBeNull();
  });

  it("links the CSV export to the job and calls the re-grade handler", () => {
    const onRegrade = vi.fn();
    render(<Scorecard evaluation={evaluation} jobId="abcdef12-0000" onRegrade={onRegrade} />);
    expect(screen.getByText("Download CSV").getAttribute("href")).toMatch(
      /\/api\/jobs\/abcdef12-0000\/evaluation\?format=csv$/,
    );
    fireEvent.click(screen.getByText("Re-grade"));
    expect(onRegrade).toHaveBeenCalledOnce();
  });

  it("disables re-grading while a job is running", () => {
    render(<Scorecard evaluation={evaluation} jobId="abcdef12-0000" onRegrade={() => {}} busy />);
    expect(screen.getByText("Re-grade").disabled).toBe(true);
  });

  it("shows partial results while grading is still going", () => {
    const partial = evaluation.questions.slice(0, 3);
    render(<Scorecard evaluation={null} live={partial} jobId="x" onRegrade={() => {}} />);
    expect(screen.getByText(/Grading… 3 question/)).toBeTruthy();
    expect(screen.queryByText("Download CSV")).toBeNull();
  });

  it("renders nothing when there is nothing to show", () => {
    const { container } = render(<Scorecard evaluation={null} live={[]} jobId="x" onRegrade={() => {}} />);
    expect(container.textContent).toBe("");
  });
});

describe("Flag", () => {
  it("copes with a flag name it has never seen", () => {
    render(<Flag name="model_output_rejected: 5 criteria" />);
    expect(screen.getByText(/model output rejected/)).toBeTruthy();
  });
});

describe("RubricReview (real rubrics)", () => {
  const mockFetch = (handler) => vi.spyOn(globalThis, "fetch").mockImplementation(handler);
  const json = (body, ok = true) => Promise.resolve({ ok, json: () => Promise.resolve(body) });

  it("lists every rubric with its source and review status", async () => {
    mockFetch(() => json(rubrics));
    const { container } = render(<RubricReview examId="feb4460eaf88" onRegrade={() => {}} />);
    await waitFor(() => expect(container.querySelectorAll(".rubric-card")).toHaveLength(15));
    expect(screen.getByText(/15 questions/)).toBeTruthy();
    expect(container.querySelectorAll(".rubric-card.needs-review").length).toBeGreaterThan(0);
  });

  it("rebuilds rubrics with a selected marking scheme", async () => {
    mockFetch(() => json({ ...rubrics, alignment: [] }));
    const onRebuild = vi.fn();
    render(
      <RubricReview
        examId="feb4460eaf88"
        onRegrade={() => {}}
        onRebuild={onRebuild}
      />,
    );
    await waitFor(() => expect(screen.getByText(/No question-answer blocks were recognized/)).toBeTruthy());
    const file = new File(["Q1. Define a process.\nAnswer: A process."], "key.txt", { type: "text/plain" });
    fireEvent.change(screen.getByLabelText("Marking scheme to rebuild rubrics"), {
      target: { files: [file] },
    });
    const button = screen.getByText("Rebuild rubrics");
    expect(button.disabled).toBe(false);
    fireEvent.click(button);
    expect(onRebuild).toHaveBeenCalledWith(file);
  });

  it("reloads rubrics after a rebuild completes", async () => {
    const fetchMock = mockFetch(() => json(rubrics));
    const { rerender } = render(
      <RubricReview examId="feb4460eaf88" onRegrade={() => {}} refreshKey={0} />,
    );
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    rerender(
      <RubricReview examId="feb4460eaf88" onRegrade={() => {}} refreshKey={1} />,
    );
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
  });

  it("blocks saving until the marks add up, then sends the edit", async () => {
    const calls = [];
    mockFetch((url, options) => {
      if (options?.method === "PUT") {
        calls.push({ url, body: JSON.parse(options.body) });
        return json({ ...rubrics.rubrics[1], edited: true });
      }
      return json(rubrics);
    });
    const { container } = render(<RubricReview examId="feb4460eaf88" onRegrade={() => {}} />);
    await waitFor(() => expect(container.querySelectorAll(".rubric-card")).toHaveLength(15));
    const card = container.querySelectorAll(".rubric-card")[1]; // A-b: one 2-mark point
    const save = within(card).getByText("Save");
    expect(save.disabled).toBe(true); // nothing changed yet
    const marks = card.querySelector('input[type="number"]');
    fireEvent.change(marks, { target: { value: "1" } });
    expect(card.querySelector(".sum.bad")).toBeTruthy();
    expect(save.disabled).toBe(true); // 1 of 2 marks: does not add up
    fireEvent.change(marks, { target: { value: "2" } });
    fireEvent.change(card.querySelector("textarea"), { target: { value: "Defines the crisis" } });
    expect(card.querySelector(".sum.ok")).toBeTruthy();
    fireEvent.click(save);
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0].url).toMatch(/\/api\/exams\/feb4460eaf88\/rubrics\/A-b$/);
    expect(calls[0].body.criteria[0]).toMatchObject({ point: "Defines the crisis", marks: 2 });
    await waitFor(() => expect(within(card).getByText("Saved.")).toBeTruthy());
  });

  it("shows the message from the server when a save is refused", async () => {
    mockFetch((url, options) =>
      options?.method === "PUT" ? json({ detail: "criteria marks add up to 3, not 2" }, false) : json(rubrics),
    );
    const { container } = render(<RubricReview examId="e" onRegrade={() => {}} />);
    await waitFor(() => expect(container.querySelectorAll(".rubric-card")).toHaveLength(15));
    const card = container.querySelectorAll(".rubric-card")[1];
    fireEvent.change(card.querySelector("textarea"), { target: { value: "changed" } });
    fireEvent.click(within(card).getByText("Save"));
    await waitFor(() => expect(within(card).getByText(/add up to 3/)).toBeTruthy());
  });

  it("lets a list criterion's items be edited as comma-separated text", async () => {
    mockFetch(() => json(rubrics));
    const { container } = render(<RubricReview examId="e" onRegrade={() => {}} />);
    await waitFor(() => expect(container.querySelectorAll(".rubric-card")).toHaveLength(15));
    const card = container.querySelectorAll(".rubric-card")[0]; // A-a: any 2 of a list
    const accepted = card.querySelector(".accepted-input");
    expect(accepted.value).toContain("Reliability");
    fireEvent.change(accepted, { target: { value: "Reliability, Maintainability, Efficiency" } });
    expect(accepted.value).toBe("Reliability, Maintainability, Efficiency");
    expect(within(card).getByText("Save").disabled).toBe(false);
  });

  it("reports a missing rubric set instead of crashing", async () => {
    mockFetch(() => json({ detail: "No rubrics for this exam yet." }, false));
    render(<RubricReview examId="e" onRegrade={() => {}} />);
    await waitFor(() => expect(screen.getByText("No rubrics for this exam yet.")).toBeTruthy());
  });
});


describe("MappingResults", () => {
  const md = ["# Questions", "", "## Question a", "What is a requirement?", "**Answer:** It states what the system must do.", "",
              "## Question 1a", "Explain the process framework.", "**Answer:** ANSWER NOT FOUND"].join("\n");

  it("splits the mapping into question and answer cards", () => {
    expect(parseMapping(md)).toEqual([
      { number: "a", question: "What is a requirement?", answer: "It states what the system must do." },
      { number: "1a", question: "Explain the process framework.", answer: "ANSWER NOT FOUND" },
    ]);
    const { container } = render(<MappingResults markdown={md} />);
    const cards = container.querySelectorAll(".qa-item");
    expect(cards).toHaveLength(2);
    expect(within(cards[0]).getByText("Qa")).toBeTruthy();
    expect(cards[1].textContent).toContain("ANSWER NOT FOUND");
  });

  it("falls back to the raw text when nothing parses", () => {
    const { container } = render(<MappingResults markdown="no headings here" />);
    expect(container.querySelector(".mapping-content").textContent).toBe("no headings here");
    expect(container.querySelector(".qa-list")).toBeNull();
  });
});
