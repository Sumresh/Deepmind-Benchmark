# --------------------------------------------------------------------------------
# Task 3: Task Switching (Cognitive Flexibility)
# ExecProbe-v1 — Executive Functions Benchmark
#
# The model alternates between two active rules cued by a fabricated operator
# token (ZARN, VELO, etc.). The scored trial always follows a rule switch —
# where perseveration errors peak. Difficulty controls switch frequency.
# --------------------------------------------------------------------------------
import csv
import kaggle_benchmarks as kbench

# Load all samples once at module level
_rows = []
with open("data/task3_task_switching.csv") as f:
    _rows = list(csv.DictReader(f))

COLORS = {"red","blue","green","yellow","purple","orange","white","black"}
SIZES  = {"small","large"}

# We register one task per difficulty level so the leaderboard shows
# a performance gradient across difficulty 1-5.

def _make_task(difficulty: int):
    samples = [r for r in _rows if int(r["difficulty"]) == difficulty]

    @kbench.task(
        name=f"Task Switching — Difficulty {difficulty}",
        description=(
            f"Cognitive flexibility: model alternates between two rules cued by "
            f"fabricated operator tokens (ZARN, VELO, etc.). Scored trial always "
            f"follows a rule switch. Difficulty {difficulty}/5 "
            f"({'rare' if difficulty==1 else 'very frequent' if difficulty==5 else 'moderate'} switches)."
        )
    )
    def task_switching(llm) -> None:
        for row in samples:
            # ── A. Prompt the model ──────────────────────────────────────────
            response: str = llm.prompt(row["prompt"])
            predicted = response.strip().lower().split()[0].strip(".,!?") if response.strip() else ""
            correct   = row["answer"].strip().lower()

            # ── B. Hard rule: answer must be a known color or size word ──────
            kbench.assertions.assert_true(
                predicted in COLORS | SIZES,
                expectation=(
                    f"[{row['id']}] Response must be a color or size word, "
                    f"got: '{predicted}'"
                )
            )

            # ── C. Hard rule: exact match with ground truth ──────────────────
            kbench.assertions.assert_true(
                predicted == correct,
                expectation=(
                    f"[{row['id']}] Expected '{correct}', got '{predicted}'. "
                    f"Active rule: {row['active_rule']}, "
                    f"is_switch_trial: {row['is_switch_trial']}"
                )
            )

            # ── D. LLM judge: did the model apply the right rule? ────────────
            # Only run judge on switch trials (the hardest, most diagnostic cases)
            if row["is_switch_trial"] == "True":
                rule_desc = (
                    f"Rule {row['op_a']}: respond with COLOR"
                    if row["active_rule"] == "A"
                    else f"Rule {row['op_b']}: respond with SIZE"
                )
                assessment = kbench.assertions.assess_response_with_judge(
                    response_text=response,
                    judge_llm=kbench.judge_llm,
                    criteria=[
                        f"The active rule was '{rule_desc}'. "
                        f"The correct answer is '{correct}'. "
                        f"The response must match this answer exactly.",
                        "The response must not show perseveration "
                        "(applying the previous rule instead of the new one).",
                    ]
                )
                for result in assessment.results:
                    kbench.assertions.assert_true(
                        result.passed,
                        expectation=(
                            f"[{row['id']}] Judge criterion '{result.criterion}' "
                            f"failed: {result.reason}"
                        )
                    )

    return task_switching


# ── Register tasks for all 5 difficulty levels ────────────────────────────────
task_switching_d1 = _make_task(1)
task_switching_d2 = _make_task(2)
task_switching_d3 = _make_task(3)
task_switching_d4 = _make_task(4)
task_switching_d5 = _make_task(5)

# ── Run all tasks ─────────────────────────────────────────────────────────────
task_switching_d1.run(kbench.llm)
task_switching_d2.run(kbench.llm)
task_switching_d3.run(kbench.llm)
task_switching_d4.run(kbench.llm)
task_switching_d5.run(kbench.llm)
