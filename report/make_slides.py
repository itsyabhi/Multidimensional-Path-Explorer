"""Builds report/Path_Explorer_Slides.pptx (16 slides, editable) and report/Slide_Script.md (what to say on each slide).
Run from Project/:  .venv-dr/bin/python report/make_slides.py     (no pptx library needed: uses report/ppt_engine.py)"""
import sys; sys.path.insert(0, "report")
from ppt_engine import *
import ppt_engine as pe
pe.TOTAL = 17
TITLES = []

def ns(title, tag=None, dark=False, notes=""):
    sl = new_slide(title, tag, dark, notes); sl.title = title; TITLES.append(title); return sl

# ===================================================================================== 1 TITLE
sl = ns(None, dark=True, notes="Good morning. Our project is called Path Explorer. A language model such as Qwen3-14B writes its answer one word piece at a time, and inside the model every step is a list of 5,120 numbers. Joined together, one answer becomes a path through a space with 5,120 dimensions. We studied 100 such paths, 438,161 steps per layer, and asked two questions: what patterns do these paths show, and can we trust the 2D pictures we use to look at them? The talk follows the usual order: the problem, the data and our pipeline with everything we tried, the tool we built, then results, a critical look at them, and conclusions.")
sl.title = "Title"; TITLES.append("Title")
add_text(sl, 0.7, 0.8, 11.5, 0.4, "GRAPHICS COURSE PROJECT  ·  IISc  ·  DECEMBER 2026", size=13, color="9AA7BB", bold=True)
add_text(sl, 0.7, 1.5, 11.9, 1.2, "Path Explorer", size=60, color="FFFFFF", bold=True, anchor="m")
add_text(sl, 0.7, 2.8, 11.5, 1.3, "Finding patterns in 100 reasoning paths of a language model, and checking where their 2D pictures can be trusted", size=24, color="CFE9E5")
add_text(sl, 0.7, 4.5, 8, 0.4, "Abhinav Yadav   ·   Garima Papnai", size=18, color="FFFFFF", bold=True)
for i, (a, b) in enumerate([("100", "reasoning paths"), ("438,161", "states per layer"), ("4", "model layers"), ("3", "methods: PCA, UMAP, t-SNE")]):
    x = 0.7 + i * 3.05; card(sl, x, 5.3, 2.9, 1.3, fill="16263F", line=None)
    add_text(sl, x + 0.1, 5.35, 2.7, 0.65, a, size=30, color=TEAL, bold=True, align="c", anchor="m", check=False)
    add_text(sl, x + 0.1, 6.0, 2.7, 0.5, b, size=13, color="DCE6F5", align="c", check=False)

# ===================================================================================== 2 PROBLEM
sl = ns("One answer is a path through 5,120 dimensions", "PROBLEM", notes="This slide explains the data and the problem in one picture. Top row: the model writes word pieces, which we call tokens. Middle row: after every token the model has an internal state, a list of 5,120 numbers; we saved it at layers 10, 20, 30 and 40. Joining the states of one answer in order gives a path. Bottom: we cannot draw 5,120 dimensions, so we flatten to 2D. The two small pictures show the danger: two red states that are far apart in reality can land next to each other in the 2D picture, and a viewer will think they are related. On the right: we have 100 answers, 438,161 states per layer. Three things make this hard: too many points, drawn paths look like tangled wool because each step moves a state by about two thirds of its own length, and every 2D picture distorts the real distances.")
add_text(sl, 0.5, 1.35, 8, 0.3, "1  The model writes tokens (word pieces)", size=12.5, color=MUTED, bold=True)
for i, t in enumerate(["<think>", "Okay", ",", " let", " me", "…", "answer"]):
    x = 0.5 + i * 1.12; card(sl, x, 1.7, 1.0, 0.5, fill=PALE, line=None, radius=0.1)
    add_text(sl, x, 1.7, 1.0, 0.5, t, size=13, color=NAVY, bold=True, align="c", anchor="m", check=False)
    line(sl, x + 0.5, 2.22, x + 0.5, 2.7, color=TEALD, width=1.5, arrow=True)
add_text(sl, 0.5, 2.74, 8, 0.3, "2  After every token we save one state = 5,120 numbers", size=12.5, color=MUTED, bold=True)
for i in range(7):
    x = 0.5 + i * 1.12; card(sl, x, 3.08, 1.0, 0.62, fill="FFF4DE", line=None, radius=0.1)
    add_text(sl, x, 3.08, 1.0, 0.62, [[("5,120", True)], "numbers"], size=11, color=AMBERD, align="c", anchor="m", after=0, check=False)
add_text(sl, 0.5, 3.88, 8, 0.3, "3  Joining the states in order gives a path; flattening it to 2D can mislead", size=12.5, color=MUTED, bold=True)
card(sl, 0.5, 4.25, 3.65, 2.65); card(sl, 4.45, 4.25, 3.65, 2.65)
add_text(sl, 0.6, 4.28, 3.5, 0.3, "Real space (5,120 numbers)", size=11.5, color=MUTED, bold=True, check=False)
add_text(sl, 4.55, 4.28, 3.5, 0.3, "2D picture", size=11.5, color=MUTED, bold=True, check=False)
real = [(0.9, 5.9), (1.5, 5.2), (2.2, 5.7), (2.9, 4.9), (3.45, 5.5), (3.0, 6.4), (1.9, 6.45)]
pic = [(4.9, 5.6), (5.5, 5.0), (6.1, 5.5), (6.7, 5.0), (7.3, 5.8), (6.15, 5.65), (5.6, 6.4)]
for pts in (real, pic):
    for a, b in zip(pts[:-1], pts[1:]): line(sl, a[0], a[1], b[0], b[1], color="9FB6E8", width=1.5)
    for k, (px, py) in enumerate(pts): dot(sl, px, py, 0.08, BLUE if k not in (2, 5) else ROSE)
add_text(sl, 0.6, 6.5, 3.5, 0.35, "the two red states are far apart", size=11, color=MUTED, check=False)
add_text(sl, 4.55, 6.45, 3.5, 0.4, "but they look like neighbours here", size=11, color=ROSE, check=False)
line(sl, 4.17, 5.6, 4.43, 5.6, color=NAVY, width=2.5, arrow=True)
head(sl, 8.55, 1.3, 4.3, "Our data")
add_text(sl, 8.55, 1.65, 4.3, 2.1, ["Qwen3-14B answered 1,000 exam questions (math and physics), one answer each.", "After every token we saved the model's state at layers 10, 20, 30, 40. Each layer is studied on its own.", "We use 100 answers: 438,161 states per layer."], size=12.5, bullet=True, after=5)
head(sl, 8.55, 3.95, 4.3, "Why it is hard", color=ROSE)
add_text(sl, 8.55, 4.3, 4.3, 2.65, [[("Too many points: ", True), "438,161 per layer."], [("Tangled lines: ", True), "each step moves a state by 64–72 % of its own length, so drawn paths look like wool."], [("Distortion: ", True), "any 2D picture pulls real neighbours apart and pushes strangers together."]], size=12.5, bullet=True, after=5)

# ===================================================================================== 3 AIMS + BACKGROUND
sl = ns("What we want to know, and the tools we start from", "BACKGROUND", notes="On the left are our four questions. One: what patterns exist among the paths, such as groups and outliers. Two: which projection method keeps the real structure best, and how does each fail. Three: where in a picture or along a path can a viewer trust what they see. Four: can a tool let a person explore all these states without drowning in clutter. On the right is the background. We compare three standard ways to flatten many numbers to two. PCA is a straight, linear shadow. UMAP builds a neighbour graph and lays it out. t-SNE preserves neighbourhoods very well but exaggerates clusters. Our reference is the 2024 paper by Munz-Körner and Weiskopf, who measure how well a 2D picture keeps neighbours. They worked with about a thousand points; we have hundreds of thousands, so we re-did their idea with exact neighbour search and replaced the parts that did not scale. The professor also advised us to study one layer at a time and said clutter is expected and has to be solved in the design.")
head(sl, 0.5, 1.3, 5.5, "Our four questions")
qs = ["What patterns do the paths show: groups, outliers, structure?", "Which method (PCA, UMAP, t-SNE) keeps the real structure best, and how does each one fail?", "Where in a picture, and along a path, can a viewer trust what they see?", "Can a tool let people explore 438,161 states without drowning in clutter?"]
y = 1.68
for i, t in enumerate(qs):
    card(sl, 0.5, y, 5.4, 0.98); pill(sl, 0.62, y + 0.28, 0.5, 0.4, f"Q{i + 1}", TEAL, "FFFFFF", size=12)
    add_text(sl, 1.25, y + 0.04, 4.6, 0.9, t, size=12.5, anchor="m"); y += 1.08
card(sl, 0.5, 6.05, 5.4, 0.9, fill=PALE, line=None)
add_text(sl, 0.62, 6.08, 5.2, 0.85, [[("Professor's advice: ", True), "study one layer at a time; clutter is expected, so solve it in the design."]], size=12, anchor="m")
head(sl, 6.2, 1.3, 6.6, "Three ways to flatten 5,120 numbers to 2")
rows = [["Method", "Idea", "Good at", "Weak at"],
        [[("PCA", True)], "A straight shadow along the directions of greatest spread", "Fast; keeps the global shape", "Squashes everything: 2 directions hold only 2–4 % of the spread"],
        [[("UMAP", True)], "Builds a neighbour graph and lays it out in 2D", "Local groups and some global shape", "Can invent gaps and put strangers side by side"],
        [[("t-SNE", True)], "Matches neighbour probabilities in 2D", "Keeps local neighbourhoods best", "Exaggerates clusters; gaps between clusters mean little"]]
tot = table(sl, 6.2, 1.68, [0.85, 2.0, 1.75, 2.05], rows, size=11.5, maxbottom=5.2)
card(sl, 6.2, 1.68 + tot + 0.2, 6.65, 6.95 - (1.68 + tot + 0.2), fill=CARD)
yy = 1.68 + tot + 0.25
add_text(sl, 6.35, yy, 6.4, 0.3, "The paper we build on", size=13, color=TEALD, bold=True)
add_text(sl, 6.35, yy + 0.32, 6.35, 6.9 - yy - 0.35, [[("Munz-Körner & Weiskopf (2024) ", True), "check how well a 2D picture of a time series keeps neighbours and step lengths."], "It was built for about 1,000 points. We have 438,161 per layer, so we kept the idea, redid it with exact neighbour search, and replaced what did not scale."], size=13.5, bullet=True, after=6)

# ===================================================================================== 4 DATA
sl = ns("Our data: 1,000 answers in six groups", "PIPELINE", notes="The pipeline starts with the data. The model is Qwen3-14B and the questions come from MMLU-Pro, 500 math and 500 physics, one thinking-mode answer each. Of 1,000 answers, 981 finished and 19 were cut off at the 16,384-token limit. All 1,000 paths together are 132 gibibytes and our laptop has 16 gigabytes of memory, so we always read one file at a time. We chose 100 paths. We did not choose them purely at random: wrong answers and cut-off answers are rare, so a plain random sample would hardly contain them. Cut-off answers are only 1.9 percent of the paths but 9 percent of all tokens. So we oversampled the rare groups, with a fixed random seed, and we store each path's group so counts can be re-weighted. The tool tells the viewer that the sample is oversampled. One caution: about one third of the correct-or-wrong labels come from a review of answers the automatic parser could not read.")
head(sl, 0.5, 1.3, 5.6, "What the data is")
add_text(sl, 0.5, 1.68, 5.6, 5.3, [
    [("Model and questions: ", True), "Qwen3-14B; MMLU-Pro math and physics questions with 10 answer options; one answer each."],
    [("Outcomes: ", True), "981 answers finished; 19 were cut off at 16,384 tokens. 886 correct, 95 wrong, 19 unknown (the cut-off ones)."],
    [("Size: ", True), "3,426,123 tokens, 132 GiB. Our laptop has 16 GB of memory, so we read one file at a time."],
    [("Where the tokens are: ", True), "92.9 % thinking, 7.0 % final answer, 0.09 % control tokens."],
    [("Label caution: ", True), "the automatic parser failed on 323 answers; a later review relabelled them, so about one third of the correct/wrong labels rest on that review."],
], size=14, bullet=True, after=9)
head(sl, 6.4, 1.3, 6.4, "How many questions in each category (all 1,000)")
rows = [["Subject", "Correct", "Wrong", "Cut off", "Total"],
        [[("Math", True)], "466", "28", "6", [("500", True)]], [[("Physics", True)], "420", "67", "13", [("500", True)]],
        [[("Total", True)], [("886", True)], [("95", True)], [("19", True)], [("1,000", True)]]]
tot = table(sl, 6.4, 1.68, [1.6, 1.2, 1.2, 1.2, 1.25], rows, size=13, maxbottom=4.0, first_color=NAVY)
add_text(sl, 6.4, 1.68 + tot + 0.15, 6.45, 2.8, ["“Cut off” means the answer hit the 16,384-token limit and has no final answer.", "Cut-off answers are only 1.9 % of the paths but 9 % of all tokens, and wrong answers are rare.", "A plain random sample would hide these cases, so the next slide shows how we chose our 100 paths."], size=13.5, bullet=True, after=8)

# ===================================================================================== 4b SUBSET
sl = ns("How we built the 100-path subset", "PIPELINE", notes="This slide shows exactly how the 100 paths were chosen. We worked only from the index file, which lists every answer with its subject, outcome and length, so no vectors had to be read for the choice. First we put the 1,000 answers into six groups: math or physics, crossed with correct, wrong, or cut off. Then we drew paths at random inside each group, with a fixed random seed of zero, using fixed quotas: 36 correct math, 36 correct physics, 12 wrong math, 12 wrong physics, and 2 cut-off in each subject. That gives 50 math and 50 physics paths, 438,161 states per layer. The table shows how many questions each group has in the full data, how many we took, and what share of the group that is. Rare groups are heavily oversampled: we took 43 percent of the wrong math answers but only 8 percent of the correct ones. We rejected a plain proportional sample: it would have about 343,000 states but contain only about 3 wrong math, 7 wrong physics and 2 cut-off paths, too few to study. We also checked that rerunning the script gives identical files, that all 100 files exist, and that each file's length matches the index. Because the sample is oversampled, the group sizes are not natural proportions, and the tool says so.")
for i, (h_, t_) in enumerate([("1  1,000 answers", "read from the index file only; no vectors needed"), ("2  Six groups", "math or physics × correct, wrong, cut off"), ("3  Draw at random", "inside each group, fixed seed 0, fixed quotas"), ("4  100 paths", "438,161 states per layer; group stored for each path")]):
    x = 0.5 + i * 3.17; card(sl, x, 1.3, 2.85, 1.25, fill=NAVY, line=None)
    add_text(sl, x + 0.1, 1.33, 2.65, 0.35, h_, size=14, color="FFFFFF", bold=True, check=False)
    add_text(sl, x + 0.1, 1.7, 2.65, 0.8, t_, size=12, color="CFE0F5")
    if i < 3: line(sl, x + 2.85, 1.92, x + 3.17, 1.92, color=TEAL, width=2.5, arrow=True)
rows = [["Group", "Questions in all 1,000", "Paths chosen", "Share of group", "States"],
        ["math, correct", "466", "36", "7.7 %", "120,996"], ["physics, correct", "420", "36", "8.6 %", "89,233"],
        ["math, wrong", "28", "12", "42.9 %", "75,358"], ["physics, wrong", "67", "12", "17.9 %", "87,038"],
        ["math, cut off", "6", "2", "33.3 %", "32,768"], ["physics, cut off", "13", "2", "15.4 %", "32,768"],
        [[("Total", True)], [("1,000", True)], [("100", True)], [("10 %", True)], [("438,161", True)]]]
tot = table(sl, 0.5, 2.8, [1.95, 1.75, 1.2, 1.3, 1.1], rows, size=12, maxbottom=5.9)
add_text(sl, 0.5, 2.8 + tot + 0.1, 7.3, 6.95 - (2.8 + tot + 0.1), [[("Rejected: a plain proportional sample. ", True), "It would give about 343,000 states but only about 3 wrong math, 7 wrong physics and 2 cut-off paths: too few to study."]], size=12, color=ROSE)
head(sl, 8.1, 2.75, 4.7, "Questions per category in our subset")
add_text(sl, 8.1, 3.1, 4.75, 1.65, [[("Subject: ", True), "math 500 → 50 paths; physics 500 → 50 paths."], [("Outcome: ", True), "correct 886 → 72; wrong 95 → 24; cut off 19 → 4."], "The app says the sample is oversampled, so group sizes are not natural proportions."], size=12.5, bullet=True, after=5)
head(sl, 8.1, 4.85, 4.7, "What we checked")
add_text(sl, 8.1, 5.2, 4.75, 1.75, ["Rerunning gives byte-identical files.", "All 100 vector files exist, and each file's length matches the index.", "The state total (438,161) was printed before any vector was read."], size=12.5, bullet=True, after=5)

# ===================================================================================== 5 PIPELINE OVERVIEW
sl = ns("Our pipeline in six steps", "PIPELINE", notes="This is the whole pipeline on one slide. Step one, the data, which we just saw. Step two, prepare the vectors so that distances mean something: we found two problems, giant states and one dominating number, and chose a recipe called zu. Step three, find every state's true neighbours, the 10 nearest states, using all 5,120 numbers, exactly, on the laptop GPU. These neighbour lists are our ground truth. Step four, shrink the data with PCA to 200 numbers, of which the first 100 feed the pictures. Step five, make the pictures: PCA, UMAP and t-SNE of all 438,161 states for each of the four layers, 12 pictures in total. Step six, judge every picture against the true neighbours. The grey box at the bottom is our rule: we always judged against the full 5,120 numbers, never against the shrunken data, and every choice was tested on the data before we adopted it. The next slides show what we tried at each step.")
steps = [("1  Data", "100 answers, 4 layers", "oversample rare wrong and cut-off answers"), ("2  Prepare", "make vectors comparable", "scale, then standardise each number (recipe “zu”)"),
         ("3  Neighbours", "10 nearest states of every state", "exact, in all 5,120 numbers, on the GPU"), ("4  Shrink", "PCA to 200 numbers", "first 100 feed the pictures"),
         ("5  Pictures", "PCA, UMAP, t-SNE", "all 438,161 states, 4 layers = 12 pictures"), ("6  Judge", "compare picture with truth", "three scores per state")]
for i, (h_, w_, c_) in enumerate(steps):
    x = 0.5 + i * 2.07; card(sl, x, 1.45, 1.8, 3.3, fill=NAVY, line=None)
    add_text(sl, x + 0.08, 1.5, 1.66, 0.4, h_, size=14, color="FFFFFF", bold=True)
    add_text(sl, x + 0.08, 1.95, 1.66, 0.95, [[("What: ", True), w_]], size=12, color="CFE0F5")
    add_text(sl, x + 0.08, 2.95, 1.66, 1.75, [[("Chosen: ", True), c_]], size=12, color="9FE3D8")
    if i < 5: line(sl, x + 1.8, 3.1, x + 2.07, 3.1, color=TEAL, width=2.5, arrow=True)
card(sl, 0.5, 5.0, 12.35, 1.95, fill=PALE, line=None)
add_text(sl, 0.7, 5.05, 12, 0.35, "Rules we followed", size=14, color=NAVY, bold=True)
add_text(sl, 0.7, 5.42, 11.9, 1.5, ["Judge every picture against the exact neighbours in all 5,120 numbers, never against the shrunken data.", "Test each option on the real data before adopting it, and keep a written record of what we rejected and why.", "The next slides show what we tried and chose at steps 2 to 6, with the numbers."], size=13, bullet=True, after=5)

# ===================================================================================== 6 PREPARATION
sl = ns("Step 2: preparing the vectors", "PIPELINE", notes="Before any distance means anything we audited the vectors and found two problems. First, 87 giant states in 38 paths, at layers 20 and 30 only: they are 4.5 to 115 times longer than normal and sit mostly on punctuation, digit and whitespace tokens. Second, dimension 731: it is positive in every state, holds about half of a state's squared length, and at layers 20 to 40 the length of a state is essentially that one number. Even after scaling vectors to length one, the average vector is still 0.73 to 0.85 long, so all states lean the same way and look more similar than they are. We tried six recipes, shown in the table. Option a only rescales, which keeps the common lean. Option b, subtracting the mean of raw vectors, created an artefact at layer 40. Option c, rescale, subtract the mean, rescale, was our first choice. Option e removes dimension 731. Option z is the paper's standardisation; used raw it throws the giants thousands of units away. We chose zu: rescale to length one, standardise each dimension using statistics computed without the giants, rescale again. The diagram at the bottom shows the four steps. The reason is that it finds more neighbours that are neighbouring tokens at layers 10 to 30, which we use as a hint, not proof, since there is no ground truth. The cost is a flatter spectrum. Distances become cosine-like, a deviation from the paper that we state openly, and we keep each state's original length as a colour.")
card(sl, 0.5, 1.35, 4.55, 2.75)
add_text(sl, 0.65, 1.4, 4.3, 0.34, "Problem 1: giant states", size=14, color=ROSE, bold=True)
add_text(sl, 0.65, 1.78, 4.3, 2.3, ["87 states in 38 paths (layers 20 and 30 only), 4.5–115 times longer than normal.", "95.4 % sit on punctuation, digit or space tokens."], size=13.5, bullet=True, after=8)
card(sl, 0.5, 4.25, 4.55, 2.7)
add_text(sl, 0.65, 4.3, 4.3, 0.34, "Problem 2: dimension 731", size=14, color=ROSE, bold=True)
add_text(sl, 0.65, 4.68, 4.3, 2.25, ["Positive in every state; holds 47–66 % of a state's squared length.", "At layers 20–40 a state's length is basically this one number.", "After scaling to length 1, the average vector is still 0.73–0.85 long: all states lean the same way."], size=13.5, bullet=True, after=8)
rows = [["Option", "What it does", "What we measured"],
        ["a", "Scale every vector to length 1", "Removes lengths and giants; the common lean stays"],
        ["b", "Subtract the mean of raw vectors, then scale", "Layer 40: first direction takes 16.6 %, almost all on dim 731: an artefact"],
        ["c", "Scale, subtract mean, scale again", "Stable centre; our first choice"],
        ["e", "Set dim 731 to 0, then scale", "Almost the same as c (neighbour overlap .91–.97)"],
        ["z", "Paper's way: standardise every number", "Used raw, giants land 692–5,321 away (normal ≈ 123)"],
        [[("zu", True)], [("Scale → standardise each number (without giants) → scale", True)], [("CHOSEN: more neighbours that are neighbouring tokens (layer 20: 8.3 % vs 2.3 % for c)", True)]]]
tot = table(sl, 5.3, 1.35, [0.75, 3.0, 3.8], rows, size=11.5, maxbottom=5.3, bold_first=True)
fy = 1.35 + tot + 0.3
add_text(sl, 5.3, fy - 0.05, 7.5, 0.3, "The zu recipe, step by step", size=12.5, color=NAVY, bold=True)
for i, t in enumerate(["state x", "scale to\nlength 1", "per number: subtract mean,\ndivide by spread", "scale to\nlength 1 again"]):
    x = 5.3 + i * 1.92; w_ = 1.65 if i != 2 else 2.2
    xs = [5.3, 7.2, 9.1, 11.5][i]; ws = [1.45, 1.45, 2.2, 1.35][i]
    card(sl, xs, fy + 0.3, ws, 0.72, fill=NAVY if i < 3 else TEALD, line=None, radius=0.1)
    add_text(sl, xs, fy + 0.3, ws, 0.72, t.split("\n"), size=11, color="FFFFFF", bold=True, align="c", anchor="m", after=0, margin=0.03, check=False)
    if i < 3: line(sl, xs + ws, fy + 0.66, [7.2, 9.1, 11.5][i], fy + 0.66, color=TEALD, width=2, arrow=True)
add_text(sl, 5.3, fy + 1.1, 7.55, 6.95 - (fy + 1.1), "Result: cosine-like distances (a deviation from the paper); each state's original length is kept as a colour; giants get no special rule (the top-2 PCA space with and without them overlaps .9965–.9998).", size=11.5, color=MUTED)

# ===================================================================================== 7 DECISIONS
sl = ns("Steps 3 to 5: what we tried and what we chose", "PIPELINE", notes="This table is the decision log for neighbours, PCA and the pictures. Row one is the most important decision. The paper looks for neighbours after shrinking to 50 PCA numbers. We tested this: at layer 20, 50 PCA directions find only 49 percent of the true neighbours, 100 find 61 percent, 200 find 70 percent. So we compute true neighbours exactly in all 5,120 numbers on the laptop GPU, 23 to 31 minutes per layer, checked against a float64 CPU calculation with no differences. Row two: UMAP and t-SNE need a smaller input, and we chose the first 100 PCA directions. Row three: we fit PCA on up to 300 states per path rather than on all states, so that each path has an equal say; otherwise the four long cut-off paths dominate. The two spaces overlap by 0.81 to 0.85. Row four: we tested subsets of 20 thousand, 50 thousand and 100 thousand states and found that the full 438,161 states are fast enough, so we did not need subsampling. Row five: smoothing only when drawing, never before analysis. Row six: at layer 30 the first UMAP run stalled; I first blamed the neighbour search, which turned out to be wrong, and we reran with exact neighbours; this is a small methodological difference we mention. Row seven: fixed seed, and seed noise is tiny.")
rows = [["Decision", "What we tried", "What we chose", "Why (numbers)"],
        [[("Where to find true neighbours", True)], "Shrunken data (PCA-50 as in the paper, PCA-100, PCA-200) or all 5,120 numbers", "All 5,120 numbers, exact, on the GPU (23–31 min per layer)", "At layer 20, PCA with 50 / 100 / 200 directions finds only 49 % / 61 % / 70 % of the true neighbours."],
        [[("Input for UMAP and t-SNE", True)], "First 50, 100 or 200 PCA directions", "First 100", "A middle size; 200 directions are stored too."],
        [[("How to fit PCA", True)], "All states equal, or up to 300 states per path (+ the 87 giants)", "Up to 300 per path + giants", "Each path has an equal say; the 4 very long cut-off paths would dominate otherwise. The two 100-direction spaces overlap .81–.85."],
        [[("How many states to draw", True)], "Random subsets of 20k, 50k, 100k, or all states", "All 438,161 states", "Fast enough: UMAP 641–3,086 s, t-SNE 195–361 s per layer."],
        [[("Smoothing the paths", True)], "Smooth the states before projecting, or only when drawing", "Only when drawing (a slider)", "Analysis stays on the real states. Evidence of jitter: consecutive states are as far apart as far-away ones (ratio .75–.84)."],
        [[("UMAP neighbours, layer 30", True)], "Approximate (default) or exact", "Exact at layer 30, approximate at 10, 20, 40", "The first layer-30 run stalled for 1.5 hours. A small difference we mention."],
        [[("Random seed", True)], "Different seeds", "Seed 0 everywhere", "Seed noise is tiny (t-SNE qs2 .585 vs .586)."]]
tot = table(sl, 0.5, 1.35, [2.2, 3.3, 2.75, 4.1], rows, size=13, maxbottom=6.95, first_color=NAVY)

# ===================================================================================== 8 MEASURES
sl = ns("Step 6: how we judge a 2D picture", "PIPELINE", notes="This slide explains the measures. We ask two questions about every state in every picture. Question A, shown on the left: did its true neighbours stay close? We take its five true nearest neighbours from the exact lists and look at where they are in the picture, as a rank. Rank one means the closest dot. Small ranks are good. The median rank at layer 20 is 8,571 for PCA, 52 for UMAP and 10 for t-SNE; pure chance would be about 219,000. The paper's own measure qs2 is a stricter version: how many of the five true neighbours are also among the five nearest dots; zero is good, one is bad. Question B, on the right, is the reverse: are the dots that look close really neighbours? We take the five nearest dots in the picture and look up their real rank among all 438,161 states. Small is good. At layer 20 the medians are 73,116, 375 and 11. You need both questions: UMAP keeps true neighbours fairly well but puts strangers close. The last row is the ceiling: after the PCA step alone, qs2 is already 0.38, so no 2D picture made from that input can do better than that.")
card(sl, 0.5, 1.3, 6.05, 2.6); card(sl, 6.8, 1.3, 6.05, 2.6)
add_text(sl, 0.65, 1.33, 5.8, 0.32, "A   Did the true neighbours stay close?", size=13, color=NAVY, bold=True, check=False)
add_text(sl, 6.95, 1.33, 5.8, 0.32, "B   Are the close dots real neighbours?", size=13, color=NAVY, bold=True, check=False)
# panel A
card(sl, 0.7, 1.72, 2.45, 1.7, fill="F7F9FC"); card(sl, 3.75, 1.72, 2.65, 1.7, fill="F7F9FC")
add_text(sl, 0.75, 1.72, 2.4, 0.28, "real space", size=10.5, color=MUTED, check=False); add_text(sl, 3.8, 1.72, 2.6, 0.28, "2D picture (ranks)", size=10.5, color=MUTED, check=False)
dot(sl, 1.95, 2.65, 0.1, NAVY)
for dx, dy in [(-0.6, -0.2), (0.45, -0.4), (0.6, 0.25), (-0.3, 0.5), (0.05, -0.6)]: dot(sl, 1.95 + dx, 2.65 + dy, 0.07, TEAL)
line(sl, 3.2, 2.57, 3.7, 2.57, color=NAVY, width=2.2, arrow=True)
dot(sl, 4.5, 2.65, 0.1, NAVY)
for gx, gy in [(4.7, 2.4), (4.25, 2.35), (4.85, 2.8), (4.3, 2.95), (5.2, 2.55), (5.0, 3.1), (4.1, 2.6), (5.5, 2.95), (4.6, 3.2)]: dot(sl, gx, gy, 0.04, "B8C2D3")
for (px_, py_, lab) in [(4.62, 2.5, "1"), (4.4, 2.82, "3"), (5.35, 2.3, "9"), (5.8, 3.05, "60"), (3.95, 2.25, "900")]:
    dot(sl, px_, py_, 0.07, TEAL); add_text(sl, px_ + 0.07, py_ - 0.2, 0.5, 0.25, lab, size=10, color=TEALD, bold=True, margin=0, check=False)
add_text(sl, 0.7, 3.45, 5.8, 0.42, "Teal = true neighbours; numbers = their place in the list of dots sorted by distance (1 = closest).", size=10.5, color=MUTED, check=False)
# panel B
card(sl, 7.0, 1.72, 2.5, 1.7, fill="F7F9FC"); card(sl, 10.1, 1.72, 2.55, 1.7, fill="F7F9FC")
add_text(sl, 7.05, 1.72, 2.4, 0.28, "2D picture", size=10.5, color=MUTED, check=False); add_text(sl, 10.15, 1.72, 2.5, 0.28, "real rank of each close dot", size=10.5, color=MUTED, check=False)
dot(sl, 8.25, 2.65, 0.1, NAVY)
for dx, dy, c in [(0.3, -0.2, TEAL), (-0.35, 0.2, TEAL), (0.5, 0.35, ROSE), (-0.5, -0.4, ROSE), (0.15, -0.5, TEAL)]: dot(sl, 8.25 + dx, 2.65 + dy, 0.07, c)
line(sl, 9.55, 2.57, 10.05, 2.57, color=NAVY, width=2.2, arrow=True)
add_text(sl, 10.2, 2.0, 2.4, 1.4, [[("2 · 4 · 7", True)], [("real neighbours", False)], [("5,000 · 90,000", True)], [("strangers", False)]], size=11.5, color=INK, after=0, check=False)
add_text(sl, 6.95, 3.45, 5.8, 0.42, "Teal = real neighbours, red = strangers placed close. Small real ranks are good.", size=10.5, color=MUTED, check=False)
rows = [["Measure", "How it is computed", "How to read it", "Layer 20: PCA / UMAP / t-SNE"],
        [[("A  True neighbours kept close", True)], "Median rank of a state's 5 true neighbours in the picture", "Small is good; pure chance ≈ 219,000", "8,571 / 52 / 10"],
        [[("A  qs2 (from the paper)", True)], "qs2 = 1 − (true neighbours also among the 5 nearest dots) / 5", "0 = all kept, 1 = none", ".997 / .861 / .636"],
        [[("B  Strangers placed close", True)], "Median real rank (among all 438,161 states) of the 5 nearest dots", "Small is good", "73,116 / 375 / 11"],
        [[("Ceiling", True)], "The same qs2 test on the shrunken (PCA-100) data, before any 2D", "Best any picture can reach", "qs2 0.38"]]
table(sl, 0.5, 4.05, [2.8, 4.6, 2.65, 2.3], rows, size=11.5, maxbottom=6.98, first_color=NAVY)

# ===================================================================================== 9 REJECTED
sl = ns("Measures from the paper that we tested and dropped", "PIPELINE", notes="We did not just copy the paper's measures; we piloted each one and recorded the verdict. The paper's qs1 compares distances. In 5,120 dimensions random pairs are about 1.42 apart and true neighbours only 0.43 to 0.78, so scaled this way qs1 was negative for 96 to 99.9 percent of states and all methods looked alike: it measures crowding, not quality. We replaced it with the rank measure. The step measures qc1 and qc2 compare each step's length in 2D and in real space. The next token's true rank had a median of 59, but in the picture it was 30 to 100 thousand places away in every layout, so every step looks like a jump, and qc2 behaves like noise. We dropped them. Crossings, where drawn lines cross: millions of crossings for only 14,708 steps. My first test suggested real crossings are informative, but you objected, and the fair test with near-misses as comparison showed no extra information: 6.8 versus 6.0 percent. Dropped; this is why we draw lines only for selected paths. Stretch, a distance-ratio score, correlates 0.91 with rank, so it adds nothing. Finally we checked the kept measures: a shuffled picture scores rank 219,006, about half of all states, scores worsen smoothly with noise, and two seeds agree.")
rows = [["Measure (paper)", "What it means", "What we found", "Verdict"],
        [[("qs1", True)], "Average 2D-minus-real distance to the 5 true neighbours, scaled to 0–1", "Random pairs are about 1.42 apart, true neighbours only 0.43–0.78. Result: negative for 96–99.9 % of states, all methods look alike. It measures crowding, not quality.", "Replaced by the rank measure"],
        [[("qc1, qc2", True)], "Length of each step in 2D minus in real space", "The next token's true rank is about 59, but its rank in the picture is about 30,000–100,000 in every layout: every step looks like a jump. qc2 behaves like noise (autocorrelation −0.07).", "Dropped: no method separation"],
        [[("Crossings", True)], "Where drawn lines cross, with a rebuilt distance", "3.1M / 9.5M / 5.6M crossings (PCA / UMAP / t-SNE) for only 14,708 steps. Fair test with near-misses: 6.8 % vs 6.0 %: no extra information.", "Dropped: lines only for selected paths"],
        [[("Stretch", True)], "Ratio of average distances, each scaled by its 5th-neighbour radius", "Correlates 0.91 with the rank measure: redundant.", "Not reported"],
        [[("Checks on the kept measures", True)], "Do rank and qs2 behave sensibly?", "A shuffled picture scores rank 219,006 (= half of all states); scores worsen smoothly with noise; two seeds agree (qs2 .585 vs .586).", "Kept: rank main, qs2 companion"]]
tot = table(sl, 0.5, 1.35, [1.9, 2.9, 5.35, 2.2], rows, size=12, maxbottom=6.9, first_color=NAVY)

# ===================================================================================== 10 FEATURES 1
sl = ns("The tool (1): views, colours, filters and selection", "THE TOOL", notes="Now the tool. We will show it live, so these two slides are a reference table of every feature: what it does and why it exists. Table one covers the main view. The layer selector switches between layers 10, 20, 30 and 40. The three pictures show PCA, UMAP and t-SNE of all 438,161 states side by side and are linked: select something in one and the same states light up in the others. Each picture header shows its own quality numbers. There are nine colourings: six describe the data, namely path type, position in the path, region, token kind, repeated stretch and original vector length, and three describe quality: true neighbours kept close, strangers placed close, and the worse of the two. Fade unreliable dots is the halo idea from the paper. Filters show only chosen groups. Box select lights up the chosen states everywhere and lists every path in the box. Zoom, pan and reset help in dense regions.")
rows = [["Feature", "What it does", "Why it is there"],
        [[("Layer selector", True)], "Switches between layers 10, 20, 30, 40; each layer is analysed on its own.", "Professor's advice: one layer at a time."],
        [[("Three linked pictures", True)], "PCA, UMAP and t-SNE of all 438,161 states side by side; a selection in one lights up the same states in the others.", "Compare the methods on exactly the same states."],
        [[("Picture headers", True)], "Show each picture's median rank, share within rank 10, and real rank of the nearest dots.", "Quality numbers are always visible."],
        [[("Colour by: data", True)], "Path type, position in path, region (thinking / final answer), token kind, repeated stretch, original vector length.", "Find out what structure each picture shows."],
        [[("Colour by: quality", True)], "True neighbours kept close, strangers placed close, or both (the worse of the two). Green = good, red = bad.", "See where a picture can mislead."],
        [[("Fade unreliable dots", True)], "Dims dots whose neighbours were lost or that sit among strangers.", "The paper's “halo” idea."],
        [[("Dot size, opacity", True)], "Sliders for the size and transparency of the dots.", "Fight overplotting."],
        [[("Filters", True)], "Tick any of the 6 groups, or use All, Math only, Physics only, Correct only, Incorrect only, Truncated only. A counter shows “showing X of 100 paths”.", "Isolate rare groups."],
        [[("Box select", True)], "Drag a box: the same states light up in all pictures, and a list shows every path in the box, sorted by states inside.", "Linked selection."],
        [[("Zoom, pan, reset", True)], "Wheel = zoom, shift+drag = pan, double-click or “Reset views” = reset; Esc and “Clear area” clear the box.", "Explore dense regions."]]
tot = table(sl, 0.5, 1.3, [2.2, 6.3, 3.85], rows, size=12.5, maxbottom=6.95, first_color=NAVY)

# ===================================================================================== 11 FEATURES 2
sl = ns("The tool (2): paths, reading, overview and timeline", "THE TOOL", notes="Table two covers working with paths. Click a dot and its whole path is selected: its line is drawn in all three pictures, blue at the start to red at the end, with a green circle for the first token and a red square for the last. Only selected paths get lines, because lines for all paths would be a hairball. The line smoothing slider averages the drawn points; it changes only the drawing, not the analysis. Pinning a token fixes a yellow ring in all pictures and fixes the reading panel, which shows 500 tokens around the token together with the question, the correct answer and the model's answer. The tooltip gives details on demand. The overview of the 100 paths places each path as a circle; two circles are close when the two paths share many true nearest neighbours; this uses the exact lists, independent of the pictures. You can colour circles by type, outcome, repeated share, length or isolation, and the one outlier gets a red dashed ring. The timeline shows, for each selected path, how trustworthy each picture is at every token. Rows with the word kept ask whether true neighbours stayed close; rows with the word close ask whether the nearest dots are real neighbours. After this we will switch to the live demo.")
rows = [["Feature", "What it does", "Why it is there"],
        [[("Select a path", True)], "Click a dot: the whole path's line is drawn in all pictures (blue = start, red = end, green circle = first token, red square = last). Only selected paths get lines.", "Lines for all paths would be a hairball."],
        [[("Line smoothing", True)], "A slider (default 21) averages the drawn points. Display only; the analysis is untouched.", "Raw lines are too jittery to read."],
        [[("Pin a token", True)], "Click a dot, a word or the timeline: a yellow ring stays in all pictures and the text stays fixed until Esc or “Unpin”.", "Follow one token across the pictures."],
        [[("Reading panel and tooltip", True)], "Show 500 tokens around the token, the question, the correct answer and the model's answer. Hover shows token, path, position, region, kind, length and quality ranks.", "Connect the pictures to the actual text."],
        [[("Selected-path chips", True)], "Selected paths appear as removable chips; hovering shows the question.", "Manage the selection."],
        [[("Overview of the 100 paths", True)], "One circle per path; close circles share many true neighbours. Size = length. Colour by type, outcome, repeated share, length or isolation. Hover shows the 3 most related paths; click selects; red dashed ring = outlier.", "See path-level groups and outliers."],
        [[("Timeline", True)], "Per selected path, along its tokens: rows “kept” and “close” for t-SNE, UMAP, PCA, then “length”, “repeat”, and “in box”. Hover or click links to the pictures.", "Where along a path can a picture be trusted?"]]
tot = table(sl, 0.5, 1.3, [2.3, 6.5, 3.55], rows, size=13, maxbottom=6.5, first_color=NAVY)
add_text(sl, 0.5, 1.3 + tot + 0.1, 12.3, 0.4, "A live demo of these features follows.", size=13, color=TEALD, bold=True)

# ===================================================================================== 12 GLOSSARY
sl = ns("Words used in the tool and in our results", "THE TOOL", notes="Here is every term you will hear or see. A true neighbour is one of a state's nearest states in the full 5,120 numbers. A rank is a place in a sorted list. A giant state is one of the 87 unusually long states. Original length is the length before scaling. Hubness counts how often a state appears in other states' neighbour lists. Own-path share is the part of a path's neighbour slots that fall inside its own path; it grows with length. A partner path is another path that receives more of a path's outside neighbours than chance, and the multiple of chance tells how much more. The path distance is the mean of the two partner ranks divided by 99, with no free parameter; it places the circles in the overview. Isolation is the mean path distance to the five closest partner paths: 0 means very related to others, 1 means unrelated. Path 43 has isolation 0.30 to 0.39 at the four layers; the next path only about 0.09; the median is about 0.04. An outlier is stricter: split the tree of paths at the top, and flag only when the small side has at most four paths; this gives only path 43. Repeated share is the part of a path's tokens that lie inside text that repeats; mostly a length effect. Token kind and region describe each token.")
L = [["Term", "Meaning"],
     ["True neighbour", "One of a state's 10 nearest states, found exactly in all 5,120 numbers."],
     ["Rank", "Place in a list sorted by distance; 1 = closest."],
     ["Giant state", "A state 4.5–115 times longer than normal (87 of them, layers 20 and 30)."],
     ["Original length", "Length of the vector before scaling (≈ dimension 731); kept as a colour."],
     ["Hubness", "How often a state is in other states' neighbour lists (at most 55–137 times)."],
     ["Own-path share", "Share of a path's neighbour slots inside the same path; grows with length."],
     ["Partner path, “× chance”", "Another path that gets more of a path's outside neighbours than chance; observed ÷ chance (example 4.0×)."]]
R = [["Term", "Meaning"],
     ["Path distance", "Mean of the two partner ranks ÷ 99 (no free setting). Places the circles in the overview."],
     ["Isolation", "Mean path distance to the 5 closest partner paths: 0 = very related, 1 = unrelated. Path 43: .30–.39; next path ≈ .09; median ≈ .04."],
     ["Outlier", "A path split off at the top of the path tree when at most 4 paths are on the small side. Only path 43, at all 4 layers."],
     ["Repeated share", "Share of a path's tokens inside text that repeats. Mostly a length effect (correlation .89)."],
     ["Token kind", "Word 51.0 %, punctuation 22.7 %, digit 18.8 %, whitespace 6.4 %."],
     ["Region", "Control, thinking or final answer (thinking = 92.9 % of tokens)."]]
t1 = table(sl, 0.5, 1.35, [1.85, 4.2], L, size=12, maxbottom=6.95, bold_first=True, first_color=NAVY)
t2 = table(sl, 6.75, 1.35, [1.6, 4.5], R, size=12, maxbottom=6.95, bold_first=True, first_color=NAVY)

# ===================================================================================== 13 RESULTS 1
sl = ns("Results (1): how good is each picture?", "RESULTS", notes="Results, part one. These charts compare each picture with the exact truth for all 438,161 states, at all four layers. Left chart: the median rank of a state's true neighbours in the picture, on a logarithmic scale, so lower is better. t-SNE is 7 to 10, UMAP 15 to 52, PCA in the thousands. Middle chart: the reverse direction, the real rank of the five nearest dots: t-SNE 8 to 12, UMAP 21 to 375, PCA tens of thousands. Right chart: qs2 from the paper, zero is good and one is bad: PCA is about one, which means essentially none of the true neighbours is kept, UMAP is 0.75 to 0.86 and t-SNE 0.58 to 0.65. Reading across: t-SNE is best in both directions at every layer. UMAP keeps true neighbours fairly well but places strangers close; at layer 20, 15 percent of UMAP's green dots, the ones that look good in the first direction, still have strangers close, against 2 percent for t-SNE. The first two PCA directions are not usable for neighbourhoods.")
cats = ["Layer 10", "Layer 20", "Layer 30", "Layer 40"]; c3 = [S_PCA, S_UMAP, S_TSNE]
bar_chart(sl, 0.5, 1.3, 4.15, 4.4, "True neighbours kept close (median rank, log scale, lower is better)", cats, [("PCA", [1972, 8571, 7018, 4981]), ("UMAP", [15, 52, 45, 35]), ("t-SNE", [7, 10, 9, 10])], c3, log=True, minv=1, maxv=100000, legend=True)
bar_chart(sl, 4.62, 1.3, 4.15, 4.4, "Strangers placed close (median real rank, log scale, lower is better)", cats, [("PCA", [47672, 73116, 63509, 48802]), ("UMAP", [21, 375, 203, 103]), ("t-SNE", [8, 11, 10, 12])], c3, log=True, minv=1, maxv=100000, legend=True)
bar_chart(sl, 8.74, 1.3, 4.15, 4.4, "qs2 (mean; 0 = good, 1 = bad)", cats, [("PCA", [.992, .997, .996, .995]), ("UMAP", [.746, .861, .855, .832]), ("t-SNE", [.583, .636, .626, .648])], c3, fmt="0.000", minv=0, maxv=1.0, legend=True)
for i, (h_, t_) in enumerate([("t-SNE is best in both directions", "at every layer: neighbours kept close rank 7–10, strangers close rank 8–12."), ("UMAP is one-sided", "it keeps true neighbours (rank 15–52) but puts strangers close (21–375). At layer 20, 15 % of its “green” dots still have strangers close (t-SNE: 2 %)."), ("2D PCA is not usable", "qs2 ≈ 1: 97–99 % of states lose all 5 true neighbours.")]):
    x = 0.5 + i * 4.17; card(sl, x, 5.85, 4.0, 1.1, fill=PALE, line=None)
    add_text(sl, x + 0.12, 5.88, 3.78, 1.05, [[(h_ + ": ", True), t_]], size=11.5, anchor="m")

# ===================================================================================== 14 RESULTS 2
sl = ns("Results (2): patterns we found in the paths", "RESULTS", notes="Results, part two: the patterns, which was the professor's main question. The chart compares how often a state's nearest neighbours share a property with the state, against what chance would give. The strongest pattern is token identity: 94 percent of nearest neighbours at layer 10, and about 70 percent at layers 20 to 40, are the same token; by chance it would be 1.5 percent. So the pictures mostly organise which token was just written. Math and physics also separate: 72 percent of nearest dots from other paths share the category, chance is 50. Outcome and position in the path are barely visible: 44 versus 39 percent, and 33 versus 25 percent. On the right: path 43 is stuck in an exact 13-token loop from token 3,107 to 16,384, repeated 1,021 times; the state at the same place in the cycle is only 0.011 away after one cycle against 0.514 between consecutive tokens, and drifts slowly; this produces the thin curves in UMAP. It is the only clear outlier at all four layers. Repetition share is mostly a length effect. Paths form a continuum, not clean clusters. And real step length varies little, so a step analysis was not worth building. Honest summary: correct versus wrong answers are essentially invisible in these pictures.")
bar_chart(sl, 0.5, 1.3, 5.9, 3.9, "Nearest neighbours that share a property: observed vs by chance (%)", ["Same token (layer 10)", "Same token (layers 20–40)", "Same category (math / physics)", "Same outcome", "Same position quarter"], [("Observed", [94, 70, 72, 44, 33]), ("By chance", [1.5, 1.5, 50, 39, 25])], [TEAL, S_PCA], fmt="0.0", minv=0, maxv=100, legend=True)
card(sl, 0.5, 5.35, 5.9, 1.6, fill=PALE, line=None)
add_text(sl, 0.65, 5.38, 5.6, 1.55, [[("In short: ", True), "the pictures mostly show which token was written, then math vs physics. Whether an answer is right or wrong is almost invisible."]], size=13, anchor="m")
items = [("Path 43 is a loop", "An exact 13-token cycle from token 3,107 to 16,384 (1,021 repeats). It drifts slowly, which makes the thin curves in UMAP. It is the only clear outlier at all four layers."),
         ("No clean groups", "Isolation of path 43 is .30–.39; the next path only about .09. All other paths form a smooth continuum."),
         ("Repetition ≈ length", "Repeated text: ~30 % of tokens in correct answers, 43–48 % in wrong ones, 74 % / 61 % in cut-off math / physics answers. But it follows path length (correlation .89)."),
         ("Steps are even", "Real step length varies little (15 %) and says nothing about outcome or category.")]
y = 1.3
for h_, t_ in items:
    card(sl, 6.65, y, 6.2, 1.34); dot(sl, 6.95, y + 0.3, 0.13, TEAL)
    add_text(sl, 7.2, y + 0.06, 5.55, 0.3, h_, size=13.5, color=NAVY, bold=True, check=False)
    add_text(sl, 7.2, y + 0.38, 5.55, 0.95, t_, size=11.5)
    y += 1.42

# ===================================================================================== 15 CRITICAL EVALUATION
sl = ns("Critical evaluation: what holds and what does not", "RESULTS", notes="A critical look at our own results. Left: how we checked. We ran 48 automated data checks and 73 checks of the tool in a real browser; all pass. Ranks and qs2 were recomputed by brute force on 300 states in each of three pictures with no mismatch. The exact neighbour lists agree with a float64 calculation, and with an earlier independent run to within 0.01. Negative controls behaved: the shuffled picture scores half of all states, and noise worsens scores smoothly. We also corrected ourselves several times: the crossing claim was withdrawn after the fair test, the word trust was renamed true neighbours kept close, and a bug that showed garbled characters in one percent of tokens was fixed. Right: what the results cannot claim. Each measure sees one direction only. About 0.38 of t-SNE's 0.64 is already lost at the PCA step, measured on layer 20 only. The scores are confounded: they correlate 0.60 with the distance to the first neighbour and minus 0.64 with path length, and 12 percent of states have flat neighbour lists. Our choice of preparation rests on a proxy, because there is no ground truth. The sample is 100 of 1,000 paths and oversampled, and a third of the labels come from a review. We did not run a user study. The box at the bottom says what we would and would not claim.")
head(sl, 0.5, 1.3, 6, "How we checked", color=TEALD)
add_text(sl, 0.5, 1.66, 6.0, 3.9, [
    [("Automated checks: ", True), "48 data checks and 73 checks of the tool in a real browser all pass."],
    [("Brute force: ", True), "ranks and qs2 recomputed on 300 states in each of 3 pictures: 0 mismatches."],
    [("Exact neighbours: ", True), "0 differences from a float64 recomputation; match an earlier independent run within 0.01."],
    [("Negative controls: ", True), "a shuffled picture scores rank 219,006; noise worsens scores smoothly; two seeds agree."],
    [("Corrections we made: ", True), "withdrew the crossing claim after the fair test; renamed “trust”; fixed a garbled-character bug."],
], size=12.5, bullet=True, after=6)
head(sl, 6.85, 1.3, 6, "What the results cannot claim", color=ROSE)
add_text(sl, 6.85, 1.66, 6.0, 3.9, [
    [("One direction each: ", True), "a green dot can still sit among strangers; qs2 is a strict test."],
    [("Loss before 2D: ", True), "0.38 of t-SNE's qs2 (.64) is already lost at the PCA step (layer 20 only)."],
    [("Confounds: ", True), "scores correlate .60 with the distance to the nearest neighbour and −.64 with path length."],
    [("No ground truth: ", True), "choosing zu over c rests on a proxy."],
    [("Sample: ", True), "100 of 1,000 paths, oversampled; one third of the correct/wrong labels come from a review."],
    [("Tool: ", True), "no user study; no touch support; token-range selection not built."],
], size=12.5, bullet=True, after=6)
card(sl, 0.5, 5.6, 12.35, 1.35, fill=PALE, line=None)
add_text(sl, 0.65, 5.63, 5.9, 1.3, [[("We would claim: ", True), "t-SNE keeps neighbourhoods best and UMAP puts strangers close (both directions, 4 layers, 2 seeds); the pictures mostly show token identity and math vs physics; path 43 is a verified loop."]], size=12, anchor="m")
add_text(sl, 6.85, 5.63, 5.9, 1.3, [[("We would not claim: ", True), "that right and wrong answers separate in the pictures, that distances between clusters mean something, or that one score alone proves a picture is trustworthy."]], size=12, anchor="m")

# ===================================================================================== 16 CONCLUSIONS
sl = ns("Conclusions and what was hard", "CONCLUSIONS", dark=True, notes="To conclude. We built Path Explorer, an interactive tool for 438,161 states per layer in four layers, with three linked projections, path-level views and exact quality scores. t-SNE is the most faithful picture in both directions, UMAP keeps neighbours but invents closeness, and the first two PCA directions are poor. The patterns that are visible are mostly token identity and math versus physics, plus one looping outlier path; right versus wrong answers are almost invisible. What was hard: the quality analysis at this scale. The paper's measures were designed for about a thousand points; with 438,161 they stopped carrying information, so we designed, tested and verified replacements, including an exact comparison of every state against every other on the GPU. Giants and dimension 731 dominated every distance until we found them. Clutter and speed needed lines moved to the GPU. Next steps: select a token range on the timeline, run a user study, handle more paths with approximate neighbour search, and add touch support. Thank you; we are happy to take questions after the demo.")
cw = [("What we found", TEAL, ["t-SNE is the most faithful picture in both directions; UMAP keeps neighbours but invents closeness; 2D PCA is poor.", "The pictures mostly show which token was written, then math vs physics. Right vs wrong answers are almost invisible.", "One path (43) is a verified loop and the only clear outlier."]),
      ("What was hard", AMBER, ["Quality analysis at this scale: the paper's measures stopped carrying information, so we designed, tested and verified replacements.", "Giants and dimension 731 dominated every distance.", "Clutter and speed: moving lines to the GPU cut drawing 15 raw paths from 4.3 s to 17 ms."]),
      ("Next steps", ROSE, ["Select a token range on the timeline.", "A user study.", "More paths (needs approximate neighbour search).", "Touch support."])]
for i, (h_, c, its) in enumerate(cw):
    x = 0.5 + i * 4.15; card(sl, x, 1.5, 3.95, 4.55, fill="16263F", line=None)
    dot(sl, x + 0.3, 1.9, 0.14, c); add_text(sl, x + 0.55, 1.72, 3.3, 0.4, h_, size=17, color="FFFFFF", bold=True, check=False)
    add_text(sl, x + 0.2, 2.25, 3.6, 3.75, its, size=13.5, color="DCE6F5", bullet=True, after=9)
add_text(sl, 0.5, 6.2, 12.3, 0.5, "Thank you   ·   Questions?", size=26, color="FFFFFF", bold=True, check=False)
add_text(sl, 0.5, 6.7, 12.4, 0.4, "Refs: Munz-Körner & Weiskopf, Visual Informatics 8(2), 2024 · van der Maaten & Hinton, JMLR 2008 · McInnes et al., arXiv:1802.03426 · Yang et al., Qwen3 Technical Report · Wang et al., MMLU-Pro (NeurIPS 2024 D&B)", size=10, color="9AA7BB", check=False)

assert cur[0] == 17, cur[0]
out = "report/Path_Explorer_Slides.pptx"; save(out, "Path Explorer", "Abhinav Yadav, Garima Papnai"); print("saved", out, "slides", cur[0])
with open("report/Slide_Script.md", "w", encoding="utf8") as f:
    f.write("# Path Explorer: what to say on each slide (about 22 minutes)\n\n")
    for i, s in enumerate(SLIDES, 1): f.write(f"## Slide {i}: {s.title}\n\n{s.notes}\n\n")
print("\n".join(WARN) if WARN else "no fit warnings")
