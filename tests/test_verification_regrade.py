from pipeline.evaluation.rubric import Criterion, Rubric
from pipeline.mapping_parser import QAItem
from pipeline.verification import experiment as E
from pipeline.verification import regrade as RG


def rubric_payload():
    r = Rubric(qid="A-a", part="A", question="Define a requirement.", max_marks=2.0, source="key",
               criteria=[Criterion(id="c1", kind="all", point="Defines a requirement", marks=2.0, marks_each=2.0)])
    return {"rubrics": [r.to_dict()]}


def item(qid="A-a", answer="A requirement states what the system must do."):
    return QAItem(qid=qid, part="A", number=qid, question="Define a requirement.", answer=answer, max_marks=2.0,
                  main=qid)


def fake(verdict):
    calls = []

    def call(prompt, schema):
        calls.append(prompt)
        return {"analysis": "c1 met", "criteria": [{"id": "c1", "verdict": verdict, "quote": "what the system must do",
                                                    "items": []}], "extra_credit": [], "justification": "ok"}

    return call, calls


def test_regrade_goes_through_the_grader_path_and_keeps_a_summary():
    call, calls = fake("full")
    out = RG.regrade_questions([item(), item("A-b")], rubric_payload(), ["A-a"], kb=None, llm_call=call)
    assert list(out) == ["A-a"] and out["A-a"]["awarded"] == 2.0 and out["A-a"]["criteria"][0]["verdict"] == "full"
    assert len(calls) == 1 and "A requirement states" in calls[0]


def test_the_verifier_never_sees_the_graders_marks():
    call, calls = fake("full")
    RG.regrade_questions([item()], rubric_payload(), ["A-a"], kb=None, llm_call=call)
    assert "awarded" not in calls[0].lower() and "grader gave" not in calls[0].lower()


def test_regrade_resumes_and_checkpoints_each_question():
    call, calls = fake("partial")
    saved = []
    done = {"A-a": {"awarded": 1.0, "status": "graded", "flags": [], "criteria": []}}
    out = RG.regrade_questions([item()], rubric_payload(), ["A-a"], kb=None, llm_call=call, resume=done,
                               checkpoint=lambda o: saved.append(dict(o)))
    assert calls == [] and out == done and saved == []  # nothing left to do
    out = RG.regrade_questions([item()], rubric_payload(), ["A-a"], kb=None, llm_call=call,
                               checkpoint=lambda o: saved.append(dict(o)))
    assert len(calls) == 1 and saved and "A-a" in saved[-1]


def row(teacher, grader, gemma, cheap, max_marks=4.0):
    delta, status = E.reconcile.agreement(grader, gemma, max_marks)
    return {"script": "S", "qid": "Q", "max": max_marks, "teacher": teacher, "grader": grader, "gemma": gemma,
            "delta": delta, "status": status, "cheap": cheap, "reasons": [], "wrong": abs(grader - teacher) >= 1}


def test_strategies_and_policies_are_measured_against_the_teacher():
    rows = [row(4, 2, 4, True),    # grader wrong, Gemma right, flagged by the cheap signal
            row(4, 4, 4, False),   # fine
            row(4, 4, 1, True),    # grader fine, Gemma wrong: a false alarm that Gemma also raises
            row(4, 2, 2, False)]   # grader wrong, nobody notices
    result = E.analyse(rows)
    assert result["wrong"] == 2 and result["strategies"]["cheap"]["wrong_caught"] == "1/2"
    assert result["strategies"]["gemma_all"]["queued"] == 2 and result["strategies"]["gemma_all"]["wrong_caught"] == "1/2"
    assert result["strategies"]["design"]["queued"] == 2  # cheap AND disputed
    assert result["strategies"]["union"]["queued"] == 2
    assert result["closer_to_teacher_on_disputes"] == {"gemma": 1, "grader": 1, "tie": 0}
    assert result["policies"]["flag_only"]["mae"] == E.policy_error(rows, "flag_only")["mae"] == 1.0
    assert result["policies"]["higher"]["mae"] == 0.5 and result["policies"]["mean"]["mae"] == 1.125
