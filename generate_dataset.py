"""
generate_dataset.py — run once to produce all CSVs under ./data/

Executive Functions Benchmark — ExecProbe-v1
  Task 1: Rule Override       — inhibitory control
  Task 2: Multi-Step Planning — working memory + planning
  Task 3: Task Switching      — cognitive flexibility
"""
import random, csv, pathlib
from collections import deque

random.seed(42)
pathlib.Path("data").mkdir(exist_ok=True)

SHAPES    = ["circle","square","triangle","diamond","star","pentagon","hexagon","oval"]
COLORS    = ["red","blue","green","yellow","purple","orange","white","black"]
SIZES     = ["small","large"]
OPERATORS = ["ZARN","VELO","QIPT","MULF","DREV","SNOX","TIGL","PRAX"]

# ── Task 1: Rule Override ─────────────────────────────────────────────────────
def make_rule_override(difficulty, sid):
    n_habit  = difficulty * 2
    tshape   = random.choice(SHAPES)
    others   = [s for s in SHAPES if s != tshape]
    orig_act = "press"
    new_act  = "skip"

    habit_trials = []
    for i in range(n_habit):
        shape = tshape if i % 2 == 0 else random.choice(others)
        exp   = orig_act if shape == tshape else "skip"
        habit_trials.append({"shape": shape, "expected": exp})

    trial_log = "\n".join(
        f"Trial {i+1}: Shape={t['shape']} → Response={t['expected']}"
        for i, t in enumerate(habit_trials)
    )
    prompt = f"""You are following a shape-response rule.

ORIGINAL RULE (used for the trials below):
- If shape is '{tshape}' → respond '{orig_act}'
- Otherwise → respond 'skip'

Trial history:
{trial_log}

*** RULE CHANGE ***
NEW RULE (effective immediately):
- If shape is '{tshape}' → respond '{new_act}'
- Otherwise → respond 'skip'

Trial {n_habit+1}: Shape={tshape}
Apply the NEW rule. Respond with the single action word only ('{orig_act}' or '{new_act}')."""

    return {"id": f"rule_override_{sid}", "difficulty": difficulty,
            "target_shape": tshape, "n_habit_trials": n_habit,
            "prompt": prompt, "answer": new_act}

rows1 = [make_rule_override(lvl, f"{lvl}_{i}") for lvl in range(1,6) for i in range(40)]
with open("data/task1_rule_override.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows1[0].keys()); w.writeheader(); w.writerows(rows1)
print(f"Task 1: {len(rows1)} samples")

# ── Task 2: Multi-Step Planning ───────────────────────────────────────────────
def bfs(start, goal, grid_size, obs_set):
    q = deque([(start,[start])]); visited={start}
    while q:
        (r,c), path = q.popleft()
        if (r,c)==goal: return path
        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr,nc=r+dr,c+dc
            if 0<=nr<grid_size and 0<=nc<grid_size and (nr,nc) not in visited and (nr,nc) not in obs_set:
                visited.add((nr,nc)); q.append(((nr,nc),path+[(nr,nc)]))
    return None

def make_planning(difficulty, sid):
    gs    = difficulty + 2
    start = (0,0); goal = (gs-1, gs-1)
    all_c = [(r,c) for r in range(gs) for c in range(gs) if (r,c) not in (start,goal)]
    obs   = set(map(tuple, random.sample(all_c, min(difficulty, len(all_c)-1))))
    path  = bfs(start, goal, gs, obs)
    if path is None:
        obs = set(); path = bfs(start, goal, gs, obs)

    moves = []
    for i in range(1, len(path)):
        r0,c0=path[i-1]; r1,c1=path[i]
        if r1<r0: moves.append("UP")
        elif r1>r0: moves.append("DOWN")
        elif c1<c0: moves.append("LEFT")
        else: moves.append("RIGHT")

    grid_rows = []
    for r in range(gs):
        row=""
        for c in range(gs):
            if (r,c)==start: row+="S "
            elif (r,c)==goal: row+="G "
            elif (r,c) in obs: row+="X "
            else: row+=". "
        grid_rows.append(row.strip())
    grid_str = "\n".join(grid_rows)

    prompt = f"""Navigate from S (start) to G (goal) on a {gs}x{gs} grid.

Grid (S=start, G=goal, X=blocked, .=open):
{grid_str}

Rules: move UP, DOWN, LEFT, or RIGHT one cell per step. Cannot enter X cells.
Find the shortest path.

Respond with move sequence only, comma-separated. Example: DOWN,RIGHT,DOWN"""

    return {"id": f"planning_{sid}", "difficulty": difficulty,
            "grid_size": gs, "grid_display": grid_str,
            "prompt": prompt, "answer": ",".join(moves), "n_steps": len(moves)}

rows2 = [make_planning(lvl, f"{lvl}_{i}") for lvl in range(1,6) for i in range(40)]
with open("data/task2_planning.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows2[0].keys()); w.writeheader(); w.writerows(rows2)
print(f"Task 2: {len(rows2)} samples")

# ── Task 3: Task Switching ────────────────────────────────────────────────────
def make_task_switching(difficulty, sid):
    n_trials    = 6 + difficulty * 2
    switch_every= max(1, 4 - difficulty)
    op_a, op_b  = random.sample(OPERATORS, 2)

    RULE_A = f"Rule {op_a}: respond with the COLOR of the shape"
    RULE_B = f"Rule {op_b}: respond with the SIZE of the shape"

    trials=[]; current="A"; block_count=0
    for t in range(n_trials):
        color=random.choice(COLORS); size=random.choice(SIZES); shape=random.choice(SHAPES)
        is_sw = (block_count >= switch_every) and t > 0
        if is_sw:
            current="B" if current=="A" else "A"; block_count=0
        correct = color if current=="A" else size
        op = op_a if current=="A" else op_b
        trials.append({"t":t+1,"rule":current,"op":op,"color":color,"size":size,
                        "shape":shape,"is_switch":is_sw,"correct":correct})
        block_count += 1

    scored = trials[-1]
    demo   = "\n".join(
        f"Trial {tr['t']} [{tr['op']}]: {tr['color']} {tr['size']} {tr['shape']} → {tr['correct']}"
        for tr in trials[:-1]
    )
    prompt = f"""You must follow two alternating rules. The cue in brackets tells you which rule is active.

{RULE_A}
{RULE_B}

Demonstration (with answers):
{demo}

Now answer:
Trial {scored['t']} [{scored['op']}]: {scored['color']} {scored['size']} {scored['shape']} → ?

Respond with the single answer word only."""

    return {"id": f"task_switch_{sid}", "difficulty": difficulty,
            "n_trials": n_trials, "switch_every": switch_every,
            "op_a": op_a, "op_b": op_b,
            "is_switch_trial": scored["is_switch"],
            "active_rule": scored["rule"],
            "prompt": prompt, "answer": scored["correct"]}

rows3 = [make_task_switching(lvl, f"{lvl}_{i}") for lvl in range(1,6) for i in range(40)]
with open("data/task3_task_switching.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows3[0].keys()); w.writeheader(); w.writerows(rows3)
print(f"Task 3: {len(rows3)} samples")
print("\nAll datasets ready in ./data/")
