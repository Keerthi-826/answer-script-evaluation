import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { AgreementChip, ReviewCard, ReviewPanel, VerifyStrip } from "./review.jsx";
import verificationFixture from "./__fixtures__/verification.json";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const verification = (decisions = {}) => ({ ...structuredClone(verificationFixture), decisions });
const entry = (qid) => verificationFixture.questions.find((q) => q.qid === qid);

describe("ReviewPanel", () => {
  it("lists the queue in order with both marks, the reasons and the page images", () => {
    const { container } = render(<ReviewPanel verification={verification()} jobId="job-1" onDecide={vi.fn()} onClear={vi.fn()} />);
    const cards = container.querySelectorAll(".review-card");
    expect([...cards].map((c) => c.querySelector(".q-id").textContent)).toEqual(["A-b", "B-6"]);
    const first = within(cards[0]);
    expect(first.getByText("verifier gives 2, grader gave 0")).toBeTruthy();
    expect(cards[0].textContent).toContain("Grader 0 / 2");
    expect(cards[0].textContent).toContain("Verifier 2 / 2");
    expect(first.getByText("The answer does not mention time, cost or quality.")).toBeTruthy();
    expect(first.getByText("Defines the crisis and gives causes.")).toBeTruthy();
    expect(first.getByAltText("booklet page 7").getAttribute("src")).toBe("http://localhost:8000/api/jobs/job-1/pages/7");
    // the diagram question shows what the page image found and which pages were looked at (answer + vision, no duplicates)
    expect(within(cards[1]).getByText(/a diagram is drawn · scores 4 with the image/)).toBeTruthy();
    expect([...cards[1].querySelectorAll(".review-pages img")].map((i) => i.alt)).toEqual(["booklet page 10", "booklet page 11"]);
  });

  it("puts the questions both models agree on in a collapsed list", () => {
    const { container } = render(<ReviewPanel verification={verification()} jobId="j" onDecide={vi.fn()} onClear={vi.fn()} />);
    const agreed = container.querySelector(".review-agreed");
    expect(agreed.textContent).toContain("Both models agree on 1 question(s)");
    expect(within(agreed).getByText("B-2b")).toBeTruthy();
  });

  it("says so when there is nothing to review", () => {
    const v = verification();
    v.script.review_queue = [];
    render(<ReviewPanel verification={v} jobId="j" onDecide={vi.fn()} onClear={vi.fn()} />);
    expect(screen.getByText(/the two models agree on every question/)).toBeTruthy();
  });

  it("shows decided questions after the open ones, with the teacher's mark and an undo", () => {
    const onClear = vi.fn();
    const { container } = render(
      <ReviewPanel verification={verification({ "A-b": { awarded: 1.5, reason: "partly right" } })} jobId="j" onDecide={vi.fn()} onClear={onClear} />,
    );
    const ids = [...container.querySelectorAll(".review-card")].map((c) => c.querySelector(".q-id").textContent);
    expect(ids).toEqual(["B-6", "A-b"]);
    const decided = container.querySelector(".review-card.decided");
    expect(decided.textContent).toContain("Your mark: 1.5 · partly right");
    fireEvent.click(within(decided).getByText("Undo"));
    expect(onClear).toHaveBeenCalledWith("A-b");
  });
});

describe("ReviewCard decisions", () => {
  const setup = (qid = "A-b") => {
    const onDecide = vi.fn();
    render(<ReviewCard entry={entry(qid)} jobId="j" onDecide={onDecide} onClear={vi.fn()} />);
    return onDecide;
  };

  it("keeps the grader's mark or uses the verifier's, with the reason typed", () => {
    const onDecide = setup();
    fireEvent.change(screen.getByPlaceholderText("Reason (optional)"), { target: { value: "answer is right" } });
    fireEvent.click(screen.getByText("Use verifier's 2"));
    expect(onDecide).toHaveBeenCalledWith("A-b", 2, "answer is right");
    fireEvent.click(screen.getByText("Keep grader's 0"));
    expect(onDecide).toHaveBeenLastCalledWith("A-b", 0, "answer is right");
  });

  it("accepts another mark only in steps of 0.5 within the question's marks", () => {
    const onDecide = setup();
    const set = screen.getByText("Set mark");
    const input = screen.getByPlaceholderText("Other");
    expect(set.disabled).toBe(true);
    for (const bad of ["3", "-1", "1.3"]) {
      fireEvent.change(input, { target: { value: bad } });
      expect(set.disabled).toBe(true);
    }
    fireEvent.change(input, { target: { value: "1.5" } });
    expect(set.disabled).toBe(false);
    fireEvent.click(set);
    expect(onDecide).toHaveBeenCalledWith("A-b", 1.5, "");
  });

  it("shows the student's answer on request", () => {
    setup();
    expect(screen.queryByText("Software crisis refers to failed projects and poor planning.")).toBeNull();
    fireEvent.click(screen.getByText(/Show the student's answer/));
    expect(screen.getByText("Software crisis refers to failed projects and poor planning.")).toBeTruthy();
  });
});

describe("VerifyStrip and chips", () => {
  it("shows progress, confidence and how many questions still need review", () => {
    const { rerender } = render(<VerifyStrip verification={null} progress={{ index: 3, total: 10 }} />);
    expect(screen.getByText(/Verifying with a second model… 3\/10/)).toBeTruthy();
    const onOpen = vi.fn();
    rerender(<VerifyStrip verification={verification()} onOpenReview={onOpen} onVerify={vi.fn()} />);
    expect(screen.getByText("gemma3:4b")).toBeTruthy();
    expect(screen.getByText("80%")).toBeTruthy();
    expect(screen.getByText(/questions need/).textContent).toContain("2");
    fireEvent.click(screen.getByText("Open review"));
    expect(onOpen).toHaveBeenCalled();
    rerender(<VerifyStrip verification={verification({ "A-b": { awarded: 2 }, "B-6": { awarded: 4 } })} onVerify={vi.fn()} />);
    expect(screen.getByText("Nothing left to review")).toBeTruthy();
  });

  it("offers to verify a script that has not been verified", () => {
    const onVerify = vi.fn();
    render(<VerifyStrip verification={null} progress={null} onVerify={onVerify} />);
    fireEvent.click(screen.getByText("Verify now"));
    expect(onVerify).toHaveBeenCalled();
    cleanup();
    const { container } = render(<VerifyStrip verification={null} progress={null} onVerify={null} />);
    expect(container.textContent).toBe("");
  });

  it("labels the agreement levels", () => {
    render(<AgreementChip status="disputed" />);
    expect(screen.getByText("disputed").className).toContain("flag-warn");
  });
});
