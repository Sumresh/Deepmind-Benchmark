# --------------------------------------------------------------------------------
# Task 2: Multi-Step Grid Planning (Working Memory + Goal-Directed Planning)
# ExecProbe-v1 — Executive Functions Benchmark
#
# Model navigates a text grid from S→G avoiding X obstacles, outputting the
# shortest valid move sequence. Accepts any valid shortest path (BFS-verified).
# Difficulty = grid size 3x3 (easy) to 7x7 (hard).
# --------------------------------------------------------------------------------
import csv
import re
from collections import deque
import kaggle_benchmarks as kbench

_rows = []
with open("data/task2_planning.csv") as f:
    _rows = list(csv.DictReader(f))

VALID_MOVES = {"UP", "DOWN", "LEFT", "RIGHT"}


def _all_shortest_paths(grid_str: str, gs: int) -> set:
    """BFS to find ALL valid shortest move sequences for a given grid."""
    lines = grid_str.strip().split("\n")
    start = goal = None
    obs = set()
    for r, line in enumerate(lines):
        for c, cell in enumerate(line.split()):
            if cell == "S":   start = (r, c)
            elif cell == "G": goal  = (r, c)
            elif cell == "X": obs.add((r, c))

    best_len = None
    q = deque([(start, [start])])
    visited_step = {start: 0}
    all_paths = []

    while q:
        (r, c), path = q.popleft()
        if best_len and len(path) > best_len:
            break
        if (r, c) == goal:
            best_len = len(path)
            all_paths.append(path)
            continue
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            step = len(path)
            if (0<=nr<gs and 0<=nc<gs
                    and (nr,nc) not in obs
                    and visited_step.get((nr,nc), 9999) >= step):
                visited_step[(nr,nc)] = step
                q.append(((nr,nc), path+[(nr,nc)]))

    valid = set()
    for path in all_paths:
        moves = []
        for i in range(1, len(path)):
            r0,c0 = path[i-1]; r1,c1 = path[i]
            if r1<r0:   moves.append("UP")
            elif r1>r0: moves.append("DOWN")
            elif c1<c0: moves.append("LEFT")
            else:       moves.append("RIGHT")
        valid.add(",".join(moves))
    return valid


def _extract_moves(text: str) -> str:
    """Extract first valid comma-separated direction sequence from model output."""
    upper = text.strip().upper()
    m = re.search(r'(UP|DOWN|LEFT|RIGHT)(?:,(UP|DOWN|LEFT|RIGHT))*', upper)
    return m.group(0) if m else upper.split("\n")[0].strip()


def _make_task(difficulty: int):
    samples = [r for r in _rows if int(r["difficulty"]) == difficulty]
    gs = difficulty + 2   # grid size: 3..7

    @kbench.task(
        name=f"Grid Planning — Difficulty {difficulty} ({gs}x{gs})",
        description=(
            f"Working memory + goal-directed planning: navigate a {gs}x{gs} grid "
            f"from S to G avoiding {difficulty} obstacle(s), outputting the shortest "
            f"valid move sequence. Difficulty {difficulty}/5."
        )
    )
    def grid_planning(llm) -> None:
        for row in samples:
            # ── A. Prompt the model ──────────────────────────────────────────
            response: str = llm.prompt(row["prompt"])
            predicted = _extract_moves(response)

            # ── B. Hard rule: all tokens must be valid direction words ────────
            parts = predicted.split(",")
            for part in parts:
                kbench.assertions.assert_in(
                    part.strip(),
                    VALID_MOVES,
                    f"[{row['id']}] '{part}' is not a valid direction (UP/DOWN/LEFT/RIGHT)"
                )

            # ── C. Hard rule: must be a valid shortest path ───────────────────
            valid_paths = _all_shortest_paths(row["grid_display"], int(row["grid_size"]))
            kbench.assertions.assert_in(
                predicted,
                valid_paths,
                f"[{row['id']}] '{predicted}' is not a valid shortest path. "
                f"Expected one of: {list(valid_paths)[:3]}{'...' if len(valid_paths)>3 else ''}"
            )

            # ── D. LLM judge: did the model show valid planning reasoning? ────
            assessment = kbench.assertions.assess_response_with_judge(
                response_text=response,
                judge_llm=kbench.judge_llm,
                criteria=[
                    "The response must contain a sequence of directions: UP, DOWN, LEFT, RIGHT.",
                    f"The path must be the shortest possible route from S to G on the grid. "
                    f"The correct shortest path is: {row['answer']}.",
                ]
            )
            for result in assessment.results:
                kbench.assertions.assert_true(
                    result.passed,
                    expectation=f"[{row['id']}] Judge: '{result.criterion}' — {result.reason}"
                )

    return grid_planning


task_planning_d1 = _make_task(1)
task_planning_d2 = _make_task(2)
task_planning_d3 = _make_task(3)
task_planning_d4 = _make_task(4)
task_planning_d5 = _make_task(5)

task_planning_d1.run(kbench.llm)
task_planning_d2.run(kbench.llm)
task_planning_d3.run(kbench.llm)
task_planning_d4.run(kbench.llm)
task_planning_d5.run(kbench.llm)
