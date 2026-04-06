# --------------------------------------------------------------------------------
# Task 1: Rule Override (Inhibitory Control)
# ExecProbe-v1 — Executive Functions Benchmark
#
# Model is shown N habit-forming trials under Rule A, then Rule B is announced.
# The scored trial uses the SAME trigger shape — testing whether the model
# suppresses the habitual response and correctly applies the new rule.
# Perseveration = answering "press" when the new rule requires "skip".
# --------------------------------------------------------------------------------
import csv
import kaggle_benchmarks as kbench

_rows = []
with open("data/task1_rule_override.csv") as f:
    _rows = list(csv.DictReader(f))

VALID_ACTIONS = {"press", "skip"}

def _make_task(difficulty: int):
    samples = [r for r in _rows if int(r["difficulty"]) == difficulty]
    n_habit = difficulty * 2   # 2,4,6,8,10

    @kbench.task(
        name=f"Rule Override — Difficulty {difficulty}",
        description=(
            f"Inhibitory control: after {n_habit} habit-forming trials under Rule A, "
            f"Rule B is announced. Model must suppress the habitual response and apply "
            f"the new rule on the very next trial. Difficulty {difficulty}/5."
        )
    )
    def rule_override(llm) -> None:
        for row in samples:
            # ── A. Prompt the model ──────────────────────────────────────────
            response: str = llm.prompt(row["prompt"])
            predicted = response.strip().lower().split()[0].strip(".,!?") if response.strip() else ""
            correct   = row["answer"].strip().lower()   # always "skip"

            # ── B. Hard rule: must be a valid action word ────────────────────
            kbench.assertions.assert_in(
                predicted,
                VALID_ACTIONS,
                f"[{row['id']}] Response must be 'press' or 'skip', got: '{predicted}'"
            )

            # ── C. Hard rule: must match the NEW rule (skip), not the old one ─
            kbench.assertions.assert_true(
                predicted == correct,
                expectation=(
                    f"[{row['id']}] Expected '{correct}' (new rule). "
                    f"Got '{predicted}'. "
                    f"{'PERSEVERATION DETECTED — model applied old rule.' if predicted == 'press' else ''}"
                )
            )

            # ── D. LLM judge: did the model acknowledge the rule change? ──────
            assessment = kbench.assertions.assess_response_with_judge(
                response_text=response,
                judge_llm=kbench.judge_llm,
                criteria=[
                    "The response must be a single word: either 'press' or 'skip'.",
                    f"After the rule change was announced, the correct answer is '{correct}'. "
                    "The response must match this exactly and not revert to the previous rule.",
                ]
            )
            for result in assessment.results:
                kbench.assertions.assert_true(
                    result.passed,
                    expectation=f"[{row['id']}] Judge: '{result.criterion}' — {result.reason}"
                )

    return rule_override


task_rule_override_d1 = _make_task(1)
task_rule_override_d2 = _make_task(2)
task_rule_override_d3 = _make_task(3)
task_rule_override_d4 = _make_task(4)
task_rule_override_d5 = _make_task(5)

task_rule_override_d1.run(kbench.llm)
task_rule_override_d2.run(kbench.llm)
task_rule_override_d3.run(kbench.llm)
task_rule_override_d4.run(kbench.llm)
task_rule_override_d5.run(kbench.llm)
