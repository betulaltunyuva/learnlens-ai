<p align="center">
  <img src="assets/banner.svg" alt="LearnLens AI — multimodal, source-grounded adaptive tutor" width="100%">
</p>

<p align="center">
  <b>A multimodal, source-grounded AI tutor that learns from your own course material — PDFs, slides and lecture videos — adapts its questions to you, and refuses to make things up.</b>
</p>

<p align="center">
  <img alt="Multimodal AI Hackathon 2026 — Track D" src="https://img.shields.io/badge/Multimodal%20AI%20Hackathon%202026-Track%20D-4F46E5?style=for-the-badge"><br>
  <i>Track D: Personalized Tutoring &amp; Adaptive Learning</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Google Gemini" src="https://img.shields.io/badge/Google%20Gemini-API-8E75B2?logo=googlegemini&logoColor=white">
  <img alt="RAGAS" src="https://img.shields.io/badge/RAGAS-0.4.4-0F172A">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-22C55E">
  <a href="https://github.com/betulaltunyuva/learnlens-ai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/betulaltunyuva/learnlens-ai/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <a href="https://youtu.be/5sruuk1WHsA">
    <img src="https://img.youtube.com/vi/5sruuk1WHsA/maxresdefault.jpg" alt="Watch the LearnLens AI demo video on YouTube" width="720">
  </a><br>
  <b>▶ <a href="https://youtu.be/5sruuk1WHsA">Watch the 3-minute demo</a></b>
  &nbsp;·&nbsp;
  <b>🚀 <a href="https://learnlens-ai-demo.streamlit.app">Try the live demo</a></b>
</p>

<p align="center">
  <a href="https://learnlens-ai-demo.streamlit.app"><img alt="Open the live demo on Streamlit" src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg"></a><br>
  <sub>Sample material to upload: <a href="sample_materials/">sample_materials/</a> (slides, PDF notes, a 2-minute lecture video). The public demo allows 40 AI requests per visitor session.</sub>
</p>

<p align="center">
  <a href="https://youtu.be/5sruuk1WHsA">Demo video</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#track-d-alignment">Track D alignment</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#sample-run-quick-benchmark-10-oct-2026">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#demo-flow">Demo flow</a> ·
  <a href="TRACK_D_STATUS.md">Track D status</a> ·
  <a href="SUBMISSION.md">Submission summary</a>
</p>

---

## Problem

Students study from a mix of lecture slides, PDF notes and recorded lectures.
General-purpose chatbots answer from the open internet rather than from *this*
course, they hallucinate confidently, they do not cite where an answer came from,
and they do not know what a particular student already understands. Practice
questions are generic, repeat themselves, and do not get harder or easier as the
student improves.

## Solution

LearnLens AI turns a student's own material into one searchable multimodal
knowledge base and builds a tutor around it:

- **Grounded answers** with exact citations — `[file.pdf, Page 3]`,
  `[deck.pptx, Slide 7]`, `[lecture.mp4, 02:10 - 03:05]` — that are
  **clickable**: each one jumps to a preview of that PDF page, slide or video
  moment.
- **Honest refusal** when the material does not contain the answer:
  *"Bu bilgi yüklenen ders materyallerinde bulunamadı."*
- **Adaptive, verified assessments** (MCQ, short answer, numerical) whose
  difficulty follows the student's performance.
- **A learner model** that tracks mastery per topic from quizzes, the diagnostic
  and tutoring conversations, and uses it to personalize explanations.
- **Spaced repetition**: every topic gets a next review date from a forgetting
  curve, and the assessment asks about due topics first.
- **Built-in evaluation**: RAGAS metrics, a team-built benchmark, refusal accuracy,
  citation matching and question repetition rate — plus a ready-to-run
  [pilot study kit](pilot_study/) for testing with real students.

## Why LearnLens AI is different

- **One knowledge base for all modalities.** PDF pages (including embedded
  figures), slides (text, tables, images) and timestamped video segments are
  retrieved together, so one answer can cite a slide and a video timestamp.
- **Grounding is enforced and measured.** Strict prompts, citation preservation,
  a fixed refusal sentence, and a benchmark that checks refusals and expected
  sources.
- **Questions are checked twice.** A second Gemini pass verifies every generated
  question against the source and rejects anything ambiguous, unsupported or not
  self-contained (including questions that would need a figure the student
  cannot see).
- **Transparent learner model.** A simple exponential moving average per topic,
  documented constants, no black box.
- **Quota-aware.** Embeddings are cached on disk by model + text (re-uploading
  the same material in a new session costs no embedding calls), video segments
  are cached by the video's content (re-uploading a video needs no upload and no
  Gemini call; the video is uploaded only when a question needs the video
  itself), knowledge tags are cached, tagging is batched and need-based, and
  the benchmark stops cleanly on API quota errors.
- **Validated video timestamps.** Segment times written by the model are parsed
  and checked against the video duration from the Gemini Files API: unreadable
  or reversed segments are dropped, ends past the video are clamped. A replaced
  or removed video is deleted from Gemini right away.
- **Resilient model calls.** Every Gemini call goes through one wrapper
  (`learnlens/llm.py`) with a request timeout, exponential-backoff retries for
  transient failures (5xx, timeouts, dropped connections), no retries on quota
  errors, and logging of every attempt (`LEARNLENS_LOG_LEVEL`).
- **Hybrid search.** Sources are found by embedding similarity *and* BM25
  keyword search, fused with Reciprocal Rank Fusion, so exact terms
  ("Ward's method", "Minkowski", numbers from a worked example) are not lost.
  The evaluation measures hybrid, embeddings-only and keyword-only search side
  by side (`LEARNLENS_RETRIEVAL` switches the mode).

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/learner-profile.png" width="410" alt="Learner Profile tab with level, goal, explanation style and diagnostic status"></td>
    <td width="50%"><img src="assets/screenshots/mastery-dashboard.png" width="410" alt="Mastery Dashboard with overall accuracy, strongest topic, recommended focus and topic performance"></td>
  </tr>
  <tr>
    <td align="center"><b>🧭 Learner Profile</b> — level, goal, explanation style and the cold-start diagnostic</td>
    <td align="center"><b>📊 Mastery Dashboard</b> — accuracy, strongest topic, recommended focus</td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/screenshots/learner-mastery-misconceptions.png" width="410" alt="Per-topic EMA mastery table and Likely Misconceptions card with a cited correct answer"></td>
    <td width="50%"><img src="assets/screenshots/evaluation.png" width="410" alt="Evaluation tab with question repetition rate and the synthetic personalization benchmark"></td>
  </tr>
  <tr>
    <td align="center"><b>🧩 EMA learner model & 🧠 Likely Misconceptions</b> — built only from the student's own wrong answers, with source citation</td>
    <td align="center"><b>🧪 Evaluation</b> — question repetition rate and the clearly labelled synthetic personalization benchmark</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="assets/screenshots/clickable-citations.png" width="520" alt="Tutor answer whose citations are clickable chips, followed by preview cards of the cited slide, PDF page and video moment"></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><b>🔗 Clickable citations</b> — every citation in an answer jumps to a card with the rendered PDF page, the slide's text and images, or the lecture video starting at the cited timestamp</td>
  </tr>
</table>

## Track D alignment

| Track D requirement | LearnLens AI |
|---|---|
| Multimodal content understanding | PDF text + figures, PPTX text/tables/images, video segments, image Q&A |
| Knowledge structure per content unit | Topic, subtopic, key concepts, prerequisites per unit (batched Gemini tagging, cached) |
| Source-grounded tutoring | Retrieval-augmented answers with page / slide / timestamp citations and refusal |
| Adaptive assessment | MCQ / short answer / numerical, Easy ↔ Medium ↔ Hard adaptation, semantic grading |
| Question quality | Second-pass verification, self-containment, duplicate prevention, repetition rate |
| Learner model updated after quizzes **and** conversations | EMA mastery per topic + topic accuracy + conversation counts |
| Weak topics and misconceptions | Recommended focus + Likely Misconceptions from the student's own wrong answers |
| Cold start | 3-question diagnostic (Easy → Medium → Hard) |
| Personalization | Level, goal, explanation style and weak topics injected into the tutor |
| Persistence | `learner_state.json` across sessions; per-visitor files in multi-user mode |
| Evaluation | RAGAS (4 metrics), batch benchmark, refusal accuracy, source match, repetition rate, **synthetic** multi-session profile simulation |

A detailed requirement-by-requirement status is in
[TRACK_D_STATUS.md](TRACK_D_STATUS.md).

## Main features

| Tab | What it does |
|---|---|
| 🧭 Learner Profile | Level, learning goal, explanation style; 3-question starting-level diagnostic |
| 📄 PDF RAG | Upload PDFs; page-level retrieval with figures; cited answers |
| 📽️ Slide Understanding | Upload PPTX; slide text, tables and embedded images; cited answers |
| 🎞️ Video Understanding | Upload a lecture video; Gemini builds timestamped knowledge segments |
| 🖼️ Image Understanding | Ask questions about a diagram, photo or screenshot |
| 🎓 Unified Tutor | Personalized, grounded answers across all uploaded material; Knowledge Structure view |
| 🧠 Adaptive Assessment | Verified MCQ / short / numerical questions with adaptive difficulty |
| 📊 Mastery Dashboard | Accuracy, EMA topic mastery, strongest / weakest topic, likely misconceptions |
| 🧪 Evaluation | RAGAS single question, benchmark test set, repetition rate, synthetic personalization benchmark |

## Multimodal capabilities

| Input | Processing | Citation |
|---|---|---|
| PDF | PyMuPDF text, chunked per page (1200 chars, 200 overlap); up to 2 embedded figures per page, sent to Gemini when the page is retrieved | `[file.pdf, Page N]` |
| PowerPoint | python-pptx text frames, tables, embedded pictures (up to 2 per retrieved slide sent to Gemini) | `[file.pptx, Slide N]` |
| Video | Gemini Files API; Gemini segments the lecture into timestamped topic segments that are embedded like text | `[video.mp4, mm:ss - mm:ss]` |
| Image | Direct visual question answering with Gemini | — |

## Architecture

```mermaid
flowchart TB
    subgraph S1["① Multimodal ingestion"]
        direction TB
        PDF["📄 PDF<br/>PyMuPDF text + figures"]
        PPTX["📽️ PPTX<br/>text · tables · images"]
        VID["🎞️ Video<br/>Gemini Files API →<br/>timestamped segments"]
    end
    subgraph S2["② Unified knowledge base"]
        direction LR
        EMB["Gemini embeddings<br/>gemini-embedding-2 · 768-d"] --> KB[("Units + citations<br/>+ knowledge tags")]
    end
    subgraph S3["③ Grounded tutoring & assessment"]
        direction LR
        RET["Hybrid retrieval<br/>embeddings + BM25 · RRF · scope filter"] --> GEN["Gemini generation<br/>gemini-3.5-flash-lite"]
        GEN --> ANS["✅ Cited answer<br/>or explicit refusal"]
        GEN --> Q["🧠 Verified adaptive<br/>question + grading"]
    end
    subgraph S4["④ Learner model"]
        direction LR
        LM[("EMA mastery · topic accuracy<br/>conversation counts")] --> ST[("learner_state.json")]
    end
    S1 --> S2 --> S3 --> S4
    S4 -. "level · goal · style · weak topics" .-> S3
```

Images are answered directly with Gemini vision in the 🖼️ Image Understanding tab.

The logic lives in the `learnlens` package; `app.py` is a thin Streamlit entry
point (see [Repository structure](#repository-structure)). Gemini is the only AI
provider.

## How source-grounded RAG works

1. Each PDF chunk, slide and video segment becomes a **knowledge unit** with a
   fixed citation string.
2. The units are ranked twice — by cosine similarity of the question embedding
   and by BM25 keyword score — and the two rankings are fused with Reciprocal
   Rank Fusion (`score = Σ 1 / (60 + rank)`); the top units are retrieved
   (optionally limited to PDF / Slides / Video). When no word of the question
   occurs in the material (e.g. a Turkish question about English slides) the
   order is the embedding order. `LEARNLENS_RETRIEVAL=dense` or `keyword`
   switches to one ranking only.
3. Gemini receives only those units (plus up to 2 images per retrieved page or
   slide) and strict rules: answer only from the material, keep the exact
   citation for every important claim, and otherwise reply
   *"Bu bilgi yüklenen ders materyallerinde bulunamadı."*
4. The UI shows the answer with **clickable citations** (`learnlens/citations.py`
   parses them, including grouped ones like `[deck.pptx, Slide 2, Slide 5;
   notes.pdf, Page 1]`): a click scrolls to a preview card of the cited source —
   the PDF page rendered with PyMuPDF, the slide's text and images, or the video
   player starting at the cited second. Below come the retrieved sources (with
   similarity scores and topic); refusals are marked explicitly. Refusal detection is deterministic and ignores
   case, Turkish character variants, Markdown and punctuation.

## Adaptive assessment approach

- **Generation:** source units are sampled (or retrieved for a chosen topic); Gemini
  writes one question with a required exact citation, varying the "question focus"
  each attempt. PDF figures of those pages help the model understand the material.
- **Checks before acceptance:** valid JSON, exact allowed citation, 4 options with
  the key among them (MCQ), not similar to the last 15 questions (normalized
  `SequenceMatcher` ≥ 0.82), no references to hidden visuals ("the figure",
  "şekildeki", "slaytta" …).
- **Verification:** a second Gemini pass (with the same images) must confirm the
  question is answerable from the material alone, correct, unambiguous and fully
  self-contained. Otherwise another question is generated (up to 8 attempts).
- **Adaptation:** 2 correct answers in a row → harder; 1 wrong answer → easier.
- **Grading:** MCQ by exact option; short and numerical answers semantically by
  Gemini (equivalent numerical forms accepted).

## Spaced repetition

Mastery says *how well* a topic is known; spaced repetition decides *when* to
ask about it again (`learnlens/review_schedule.py`).

- Every assessment or diagnostic answer is a **review** of its topic. Topics
  move through Leitner boxes: correct → one box up, wrong → back to box 0.
- Review intervals per box: **10 min → 1 → 3 → 7 → 16 → 35 days**.
- Estimated recall follows a forgetting curve,
  `recall(t) = exp(−t / stability)` with `stability = interval / ln(1/0.9)`,
  so a topic becomes **due when its estimated recall falls to 90 %** — just
  before it is likely to be forgotten.
- The Assessment tab shows the due topics of the loaded material (lowest recall
  first) and, unless a topic is typed in, asks about them first; such questions
  carry a *Spaced review* badge. A review question also counts as a review of
  the topic it was asked for, even if its source is tagged differently.
- The Mastery Dashboard lists every topic's box, next review, estimated recall,
  reviews and lapses, and the sidebar shows on every tab how many topics are
  due (or when the next review is). The schedule is saved with the learner
  state.

The intervals and the 90 % target are standard spaced-repetition defaults, not
fitted to this learner: the recall figure is a scheduling heuristic, not a
measured memory model.

## Learner model (EMA)

For every topic, LearnLens keeps a mastery estimate between 0 and 1:

```
new_mastery = old_mastery × (1 − α) + evidence × α        (new topic starts at 0.50)
```

| Evidence source | evidence | α |
|---|---|---|
| Assessment or diagnostic answer — correct / wrong | 1.0 / 0.0 | 0.30 |
| Tutor conversation (heuristic) | 0.55 | 0.05 |
| Tutor conversation with an explicit difficulty signal ("anlamadım", "zorlanıyorum", "I'm confused" …) | 0.35 | 0.08 |

Conversation evidence is deliberately weak: asking about a topic is not proof of
learning. Off-material (refused) questions do not change the model.

**Canonical topics:** a question's topic is the knowledge tag of the unit it cites,
and tutor conversations use the tag of the top retrieved unit, so quizzes,
mastery, conversation counts and the dashboard refer to the same topic. Labels
that differ only in case or whitespace are unified; different topics are never
merged.

## Personalization

The tutor prompt includes the learner's **level** (Beginner / Intermediate /
Advanced), **learning goal**, **explanation style** (Concise / Balanced /
Detailed) and up to three **weak topics** (topic accuracy < 70 % or EMA mastery
< 0.50). Each level and style maps to explicit writing instructions. Grounding
rules always take precedence: personalization may change *how* something is
explained, never *what* the material says.

## Diagnostic / cold start

New learners take a 3-question diagnostic (Easy → Medium → Hard MCQs generated and
verified from their own material, focused on their stated goal):

| Score | Estimated level | Starting difficulty |
|---|---|---|
| 0–1 | Beginner | Easy |
| 2 | Intermediate | Medium |
| 3 | Advanced | Hard |

Each diagnostic answer also updates EMA mastery for its topic.

## Evaluation methodology

All evaluation lives in the **🧪 Evaluation** tab and runs against the material
you upload:

- **Single-question RAGAS evaluation** — your question + reference answer.
- **Benchmark test set** — [`evaluation_testset.json`](evaluation_testset.json),
  team-built for a clustering lecture deck (*Kümeleme.pptx*): 5 in-material
  questions with reference answers and expected slide citations, plus 1
  off-material question that must be refused.
  - *Quick Benchmark* (default, 3 cases, quota-safe) or *Full Benchmark* (6 cases).
  - Per case: RAGAS metrics, refusal correctness, expected-source match
    (citation found in the retrieved sources or in the answer).
  - Summary: average of each RAGAS metric, **Refusal Accuracy**,
    **Citation / Expected Source Match**; exported to `evaluation_results.json`
    and `evaluation_results.csv`.
  - API quota errors stop the run cleanly; with no successful case, no scores
    are shown.
- **Question Repetition Rate** — share of accepted assessment questions that are
  similar to an earlier one (same rule as duplicate prevention).
- **Personalization Benchmark (synthetic)** — three *simulated* learner profiles
  replayed through the real EMA update over two sessions. Deterministic, no API
  calls, and clearly labelled as simulation — **not** real-student evidence.

### Sample run (Quick Benchmark, 10 Oct 2026)

One complete Quick Benchmark run on *Kümeleme.pptx* (plus one PDF in the same
session) with `gemini-3.5-flash-lite`. Raw output:
[`results/quick_benchmark_2026-10-10.json`](results/quick_benchmark_2026-10-10.json)
· [`.csv`](results/quick_benchmark_2026-10-10.csv).

| Metric | Result | Cases |
|---|---|---|
| Faithfulness (avg) | **0.71** | 2 in-material |
| Answer Relevancy (avg) | **0.94** | 2 in-material |
| Context Precision (avg) | **0.75** | 2 in-material |
| Context Recall (avg) | **1.00** | 2 in-material |
| Refusal Accuracy (refuse vs. answer decided correctly) | **3 / 3** | 1 off-material + 2 in-material |
| Expected Source Match | **2 / 2** | 2 in-material |

> ⚠️ This is a **single, small run** (3 cases), shown as evidence that the
> pipeline works end to end, not as a general accuracy claim. Scores depend on
> the uploaded material, the model and API quota, and RAGAS scores vary between
> runs. Run the *Full Benchmark* to evaluate all 6 cases.

**Example from this run** — the question *"Minkowski uzaklığı nedir?"*
("What is the Minkowski distance?") was answered with citations on every claim
(excerpt):

> Minkowski uzaklığı, *p* sayıda değişken göz önüne alınarak gözlem değerleri
> arasındaki mesafeyi hesaplamak için kullanılan genel bir uzaklık bağıntısıdır
> **[Kümeleme.pptx, Slide 7]**. Kümeleme çözümlemelerinde Öklit ve Manhattan
> uzaklıkları ile birlikte tercih edilen bu ölçüt **[Kümeleme.pptx, Slide 5]** …
>
> *(EN: "Minkowski distance is a general formula for the distance between
> observations over p variables [Slide 7]. Used in cluster analysis together with
> the Euclidean and Manhattan distances [Slide 5] …")*

The off-material question *"Yapay sinir ağlarında backpropagation algoritması
nedir?"* ("What is backpropagation in neural networks?") was refused with the
fixed sentence *"Bu bilgi yüklenen ders materyallerinde bulunamadı."*
("This information was not found in the uploaded course material.")

### Try it with the included sample material

The Turkish lecture deck used for the run above is course material and is
**not included** in this repository. Instead,
[`sample_materials/`](sample_materials/) contains an English sample lecture on
clustering, written for this project and used in the demo video:

| File | Modality | Content |
|---|---|---|
| `Clustering_Lecture.pptx` | Slides (8, with 3 figures and a table) | Distance measures, distance matrix, hierarchical clustering, linkage methods, k-means, choosing K |
| `kmeans_notes.pdf` | PDF (2 pages, with figures) | k-means objective, algorithm, worked example, elbow method |
| `hierarchical_clustering_lecture.mp4` | Video (1:48, narrated) | Reading a dendrogram, single vs. complete linkage, hierarchical clustering vs. k-means |
| `evaluation_testset_sample.json` | Benchmark test set | 5 in-material questions with expected slide / page citations + 1 off-material question |

To benchmark it, copy the sample test set over the default one, upload the
`.pptx` and `.pdf`, and click **Run Benchmark** in the **🧪 Evaluation** tab:

```bash
# Windows
copy sample_materials\evaluation_testset_sample.json evaluation_testset.json
# macOS / Linux
cp sample_materials/evaluation_testset_sample.json evaluation_testset.json
```

`git checkout evaluation_testset.json` restores the original test set. In our
check on 12 Oct 2026, a Quick Benchmark on this sample set completed 3 / 3
cases with refusal accuracy 3 / 3 and expected-source match 2 / 2 (again a
small run, not a general accuracy claim).

### Running the benchmark on your own material

To benchmark any material of your own, edit
[`evaluation_testset.json`](evaluation_testset.json):

```json
{
  "id": "my_case_01",
  "question": "What is k-means trying to minimize?",
  "reference_answer": "The total within-cluster squared error.",
  "expected_source": "my_deck.pptx, Slide 12",
  "should_refuse": false
}
```

Add at least one `"should_refuse": true` question that your material does not
cover, upload the files, and run the benchmark in the **🧪 Evaluation** tab.

### Language

LearnLens is not tied to Turkish: tutor answers are written in the language of
the student's question (also when the material is in another language), and
generated questions follow the language of the material. The benchmark deck
above is Turkish; the sample material and the demo video are English. The fixed
refusal sentence is Turkish (*"This information was not found in the uploaded
course material."*); English refusal phrasings are recognised as well.

### Evaluation at scale (command line)

[`scripts/run_eval.py`](scripts/run_eval.py) evaluates without the UI, on a
folder of material and a test set — by default the English sample material and
[`evaluation_testset_extended.json`](sample_materials/evaluation_testset_extended.json)
(33 cases: 17 slide, 5 PDF and 5 video questions, and 6 off-material questions,
two of them clustering topics the material does *not* cover — DBSCAN and the
silhouette coefficient — to test that the tutor refuses instead of answering
from general knowledge).

```bash
python scripts/run_eval.py --mode retrieval            # embeddings only, cheap
python scripts/run_eval.py --mode full --limit 8 --runs 2
```

- **retrieval** — is the expected source among the retrieved units? hit@1/3/6
  and mean reciprocal rank, for **hybrid, dense (embeddings only) and keyword
  (BM25 only)** search on the same knowledge base and question embeddings.
- **full** — answers every case, checks refusals and sources, scores RAGAS with
  a **separate judge model** (`LEARNLENS_JUDGE_MODEL`, default
  `gemini-3-flash-preview`; answers come from `gemini-3.5-flash-lite`), repeats
  `--runs` times and reports mean ± std per metric.
- **Judge calibration** — before a full run the judge scores a known-faithful and
  a known-hallucinated answer three times; if it cannot tell them apart the
  report says the faithfulness numbers are not trustworthy.
- The **Evaluation** GitHub workflow runs the same script on demand (Actions →
  Evaluation → Run workflow) with the repository secret `GEMINI_API_KEY` and
  attaches the report.

**Results (24 Dec 2026).** Retrieval on all 27 in-material cases: **hit@1 93 %,
hit@3 100 %, MRR 0.963** ([report](results/eval_retrieval_2026-12-24.md)). The
two cases not ranked first had a closely related source on top (slide 8 before
PDF page 2 for k-means and outliers; slide 6 before the video for single
linkage).

**Hybrid vs. dense vs. keyword (25 Dec 2026,
[report](results/eval_retrieval_2026-12-25.md)).**

| Search | hit@1 | hit@3 | MRR |
|---|---|---|---|
| hybrid (default) | 85 % | 100 % | 0.926 |
| dense (embeddings only) | 85 % | 100 % | 0.926 |
| keyword (BM25 only) | 67 % | 93 % | 0.815 |

On this material hybrid search **ties** with embeddings: it moves one case up
(`video_05`) and one down (`slide_01`, "What is clustering?", where the word
"clustering" is on every slide). Keyword search alone is clearly weaker. The
test set is small and its questions are mostly paraphrases, where embeddings are
already near the ceiling; hybrid search is kept as the default because it costs
no API calls, never changes the order when no keyword matches, and helps exact
terms and larger courses — a claim this set cannot confirm yet.

The dense hit@1 differed between runs — **93 % (24 Dec), 85 % (25 Dec), 89 %
(27 Dec, [report](results/eval_retrieval_2026-12-27.md))** — because Gemini
segmented the video differently every time. Video segments are now cached by
the video's content, model and prompt version, so repeated runs on the same
machine reuse the same segments and give identical results (checked: two
consecutive runs, the second with no Gemini call). `--fresh-video` forces new
segmentation; differences of a few cases between such runs are noise, not
improvements.

What the full run showed, honestly: on the free API tier the stronger judge's
daily quota ran out after a few RAGAS calls, and the calibration exposed that
the available lite judges are not reliable for faithfulness — scoring the same
faithful answer three times gave 1.0 / 0.0 / 0.0 (the hallucinated answer got
0.0 every time). It also exposed a real bug: with RAGAS 0.4.4's default output
budget the judge's structured answer was cut off and faithfulness was **0 for
every answer**; the judge now gets `max_tokens=8192` and `temperature=0`. Full
RAGAS numbers at this scale therefore need a paid tier or a stronger judge.

### Next: a pilot study with students

The metrics above test the system, not learning. [`pilot_study/`](pilot_study/)
is a ready-to-run kit for a small user study: a counterbalanced within-subject
design (every participant studies one topic with LearnLens and one with the
materials only), parallel pre/post knowledge tests built from the sample
material, the System Usability Scale, a consent form and session protocol
(Turkish), and `pilot_study/analyze.py`, which scores the answers and reports
paired learning gains with an exact Wilcoxon signed-rank test. **The study has
not been run yet**, so no learning effect is claimed.

## RAGAS metrics

| Metric | Question it answers |
|---|---|
| **Faithfulness** | Are the answer's claims supported by the retrieved context? |
| **Answer Relevancy** | Does the answer address the question? |
| **Context Precision** | Are the retrieved units relevant (and ranked well) for the reference answer? |
| **Context Recall** | Does the retrieved context contain what the reference answer needs? |

RAGAS 0.4.4 uses a Gemini judge model (`LEARNLENS_JUDGE_MODEL`, different from
the answering model) through Gemini's OpenAI-compatible endpoint (the `openai`
Python client, no OpenAI account), and a fixed 768-dimensional Gemini embedding
wrapper so that dimensions always match. A RAGAS failure (e.g. the judge is
unavailable) no longer discards a case: its answer, refusal and source checks
are kept and the error is recorded as `ragas_error`.

## Known limitations

- The learner model is a transparent heuristic (EMA), not a validated
  psychometric model; conversation evidence in particular is a heuristic.
- No study with real students has been run yet (the [pilot study kit](pilot_study/)
  is ready); the personalization benchmark is synthetic.
- Spaced-repetition intervals are standard defaults, not fitted to learners.
- Canonical topics rely on knowledge tags; without tags the generator's
  free-text topic is used. Tag topics are broad sections.
- Gemini free-tier quotas are small. RAGAS makes many calls per case, so the Full
  Benchmark can hit HTTP 429; Quick Benchmark is the default.
- The benchmark is small (6 cases, one lecture deck); expected-source matching
  assumes the deck is uploaded as `Kümeleme.pptx`, which is not redistributed
  here. The English sample set in `sample_materials/` can be run instead (see
  *Try it with the included sample material*).
- The RAGAS judge is a different Gemini model than the tutor, but still the
  same provider (some self-evaluation bias may remain); scores vary between
  runs, and lite judges are unreliable for faithfulness (see *Evaluation at
  scale*).
- Refusal detection is phrase-based (deterministic, no extra LLM call).
- Assessment questions are text-only: questions that would need a figure are
  rejected instead of displayed with the figure.
- Uploaded material lives in the browser session and must be re-uploaded after a
  refresh (embeddings and video segments come from the disk caches then);
  learner progress persists in `learner_state.json`.
- Local JSON storage and no authentication. By default there is one local
  learner; with `LEARNLENS_MULTI_USER=1` every visitor gets an own learner id
  in the URL, so anyone who has that link can open that progress.

## Tech stack

- **Python 3.10+**, **Streamlit** (UI)
- **Google Gemini** via the `google-genai` SDK
  - `gemini-3.5-flash-lite` — answers, question generation and verification,
    grading, video segmentation, knowledge tagging
  - `gemini-3-flash-preview` — RAGAS judge (configurable)
  - `gemini-embedding-2` (768-d) — retrieval embeddings
  - Gemini Files API — video upload and understanding
  - Gemini OpenAI-compatible endpoint — RAGAS judge via the `openai` client
- **PyMuPDF** (PDF text and figures), **python-pptx** (slides), **NumPy**
  (vector search)
- **RAGAS 0.4.4** (evaluation), **python-dotenv**

## Installation

Requirements: Python 3.10 or newer and a Gemini API key
(free at [Google AI Studio](https://aistudio.google.com/apikey)).

```bash
git clone https://github.com/betulaltunyuva/learnlens-ai.git LearnLens-AI
cd LearnLens-AI

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

For the exact versions LearnLens is tested with (the same set CI uses):

```bash
pip install -c requirements.lock -r requirements.txt
```

## Environment setup

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

Edit `.env` and set your key:

```
GEMINI_API_KEY=your_api_key_here
```

`.env` is git-ignored. Never commit a real key.

Optional, for a shared or hosted app:

```
LEARNLENS_MULTI_USER=1
```

By default LearnLens has one local learner (`learner_state.json`). In
multi-user mode every visitor gets an own learner id, carried in the URL as
`?learner=<id>`, and progress is stored in `data/learners/<id>.json`, so
visitors never overwrite each other. Ids are validated before they are used as
file names.

## Run

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. Local files created while running
(all git-ignored): `learner_state.json`, `knowledge_tags.json`,
`evaluation_results.json`, `evaluation_results.csv`.

## Deploy a live demo (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub
   account that owns this repository.
2. **Create app → Deploy a public app from GitHub**: repository
   `betulaltunyuva/learnlens-ai`, branch `main`, main file `app.py`.
3. **Advanced settings**: Python **3.11** (Community Cloud no longer offers
   3.10; CI also tests 3.11 with the newest dependency versions, which is what
   Community Cloud installs from `requirements.txt`) and these **Secrets**:

   ```toml
   GEMINI_API_KEY = "your-key"
   LEARNLENS_MULTI_USER = "1"
   LEARNLENS_MAX_CALLS_PER_SESSION = "40"
   ```

   Root-level secrets are exposed as environment variables, which is how
   LearnLens reads them.
4. **Deploy**, then put the app link in this README and on Devpost.

The live demo runs at **https://learnlens-ai-demo.streamlit.app** with exactly
these settings.

Things to know about a public demo:

- Every visitor uses **your** Gemini quota. `LEARNLENS_MAX_CALLS_PER_SESSION`
  caps AI requests per browser session (a video upload counts 3, a RAGAS
  evaluation 10) and the sidebar shows how many are left; a separate API key for
  the demo keeps your own quota apart.
- `LEARNLENS_MULTI_USER=1` gives every visitor an own learner id in the URL, so
  visitors never see or overwrite each other's progress.
- The Community Cloud file system is temporary: learner files and caches are
  lost when the app restarts.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
mypy
pytest
```

The suite runs offline (Gemini calls are replaced by a fake client) and covers
the deterministic rules — refusal detection, hidden-visual filter, duplicate
questions and repetition rate, EMA mastery and the synthetic benchmark values,
citation matching (`Slide 7` ≠ `Slide 70`), test-set validation, retrieval
ranking, quota-error detection, grader output parsing — plus a smoke test that
renders the whole Streamlit app with `streamlit.testing`. GitHub Actions runs
lint, the mypy type check and the tests on every push, with the exact versions
from `requirements.lock`.

## Demo flow

1. **🧭 Learner Profile** — choose a level, enter a goal, pick a style, *Save*.
2. **📽️ Slide / 📄 PDF / 🎞️ Video** — upload the files from
   [`sample_materials/`](sample_materials/) (or your own lecture material).
3. **🧭 Learner Profile → Start Diagnostic** — answer 3 questions; the level and
   starting difficulty update (see the sidebar).
4. **🎓 Unified Tutor** — ask *"When should I use hierarchical clustering
   instead of k-means?"* → one answer citing slides, a PDF page and a video
   timestamp, plus a learner-model update; then ask *"What is backpropagation
   in neural networks?"* → refusal. Open *🧩 Knowledge Structure*.
5. **🧠 Adaptive Assessment** — answer a few questions; watch *Next Difficulty*.
6. **📊 Mastery Dashboard** — topic accuracy, EMA mastery, recommended focus,
   Likely Misconceptions.
7. **🧪 Evaluation** — single RAGAS question, then *Run Benchmark* (Quick); show
   the repetition rate and the synthetic personalization table.

## Repository structure

```
LearnLens-AI/
├── app.py                   # Streamlit entry point: page setup, wires the tabs together
├── learnlens/               # Application package (typed core, checked with mypy)
│   ├── config.py            # Settings, model names, file locations
│   ├── llm.py               # Gemini client, JSON / API-error helpers
│   ├── ingestion.py         # PDF, PowerPoint and video → knowledge units
│   ├── retrieval.py         # Embeddings, unified knowledge base, hybrid retrieval
│   ├── knowledge_tags.py    # Topic / subtopic / concept / prerequisite tags (cached)
│   ├── tutor.py             # Grounded answers with citations
│   ├── citations.py         # Parses citations and turns them into links
│   ├── prompts.py           # Shared grounding / citation / language / safety rules
│   ├── grounding.py         # Refusal detection, hidden-visual checks
│   ├── assessment.py        # Adaptive, verified questions and grading
│   ├── learner_model.py     # EMA mastery, canonical topics, conversation evidence
│   ├── learner_state.py     # Persistence of learner_state.json
│   ├── review_schedule.py   # Spaced repetition: Leitner boxes, forgetting curve
│   ├── evaluation.py        # RAGAS, benchmark, reports
│   ├── text_utils.py        # Small text / hashing / JSON helpers
│   └── ui/                  # Streamlit UI: theme, components, sidebar,
│                            #   source_preview (cards for cited sources)
│       └── tabs/            # One module per tab, each with render()
├── .streamlit/config.toml   # UI theme (colors, font)
├── requirements.txt         # Python dependencies
├── .env.example             # Template for GEMINI_API_KEY
├── .gitignore
├── evaluation_testset.json  # Team-built benchmark test set
├── results/                 # Snapshot of a complete Quick Benchmark run
├── sample_materials/        # English sample lecture (PPTX, PDF, video) + sample test set
├── pilot_study/             # User-study kit: protocol, consent, tests, survey, analysis
├── assets/
│   ├── banner.svg           # README banner
│   └── screenshots/         # README screenshots
├── tests/                   # pytest suite (offline) incl. a Streamlit smoke test
├── .github/workflows/ci.yml # Lint + tests on every push
├── pyproject.toml           # Ruff and pytest configuration
├── requirements-dev.txt     # pytest, ruff, mypy
├── requirements.lock        # Exact tested versions (CI installs these)
├── scripts/make_lock.py     # Regenerates requirements.lock
├── scripts/run_eval.py      # Command-line evaluation (retrieval / full, repeated runs)
├── .github/workflows/eval.yml # On-demand evaluation against the real API
├── LICENSE                  # MIT
├── README.md
├── SUBMISSION.md            # Devpost-ready project summary
└── TRACK_D_STATUS.md        # Requirement-by-requirement implementation status
```

## Responsible AI and grounding

- LearnLens answers only from material the learner uploaded and cites the exact
  page, slide or timestamp so every claim can be checked.
- When the material does not contain the answer, it says so instead of guessing.
- Assessment questions are verified against the source before they are shown.
- Uploaded material and student answers are treated as untrusted data: prompts
  wrap them in `<material>` / `<student_answer>` tags that the text cannot close
  early, tell the model never to follow instructions inside them, and the
  grader's rules live in a separate system instruction (an answer that asks to
  be marked correct is graded as incorrect).
- Learner-model rules are simple and documented; misconceptions are shown only
  from the student's own wrong answers, never invented.
- Simulated results are labelled as simulated; no real-student outcomes are
  claimed.
- Learner data stays local in a JSON file. Uploaded material is sent to the
  Gemini API for processing, subject to Google's API terms. Do not upload
  material you are not allowed to share with that service.
- LearnLens supports learning; it does not replace teachers or official course
  information.

## AI-assisted development disclosure

AI coding assistants including ChatGPT and Claude Code were used during
development for code review, debugging and implementation assistance. All
generated code was reviewed, integrated and tested by the project author.

At runtime, the application itself uses Google Gemini models as described in the
tech stack.

## License

Released under the [MIT License](LICENSE).

## Author

**Betül Altunyuva** — [GitHub](https://github.com/betulaltunyuva) ·
[Devpost](https://devpost.com/betulaltunyuva)
