# Pilot study kit

Everything needed to run a small user study of LearnLens AI and turn the
answers into a report. The study has **not been run yet**; no results are
claimed until `results/pilot_results.md` exists from real participants.

**Question:** do students learn more in 10 minutes with LearnLens than with
the same material on their own, and do they find it usable?

## Design

- **Within-subject, counterbalanced.** Every participant studies two topics
  from the sample material for 10 minutes each: one with LearnLens, the
  other with the materials only (PDF, slides, video in normal viewers). So
  every participant is their own control.
- **Topics:** k-means (`kmeans_notes.pdf`, slides 7–8) and hierarchical
  clustering (slides 4–6, the lecture video). Topic order is fixed (k-means
  first).
- **Four groups** (assigned in rotation, P01 → G1, P02 → G2, …) balance which
  topic gets LearnLens and which of the two parallel test forms is the pre-
  and which the post-test:

  | Group | LearnLens topic | Pre-test | Post-test |
  |---|---|---|---|
  | G1 | k-means | Form 1 | Form 2 |
  | G2 | hierarchical clustering | Form 1 | Form 2 |
  | G3 | k-means | Form 2 | Form 1 |
  | G4 | hierarchical clustering | Form 2 | Form 1 |

- **Measures:** pre/post knowledge test (6 multiple-choice items per topic,
  with an "I don't know" option), System Usability Scale, six
  LearnLens-specific Likert items, a preference question and three open
  questions.
- **Session:** about 40 minutes per participant (consent 3, pre-test 8, two
  study blocks 2 × 10, post-test 8, questionnaire 5).
- **Size:** at least 8 participants (two per group); 12–16 is better. With
  fewer than 8 the report marks the results as exploratory.

## Files

| File | For | Language |
|---|---|---|
| [`uygulama_protokolu.md`](uygulama_protokolu.md) | Researcher: setup, script and timing of a session | Turkish |
| [`onam_formu.md`](onam_formu.md) | Participant: informed consent | Turkish |
| [`test_form_1.md`](test_form_1.md), [`test_form_2.md`](test_form_2.md) | Participant: parallel knowledge tests | Turkish |
| [`anket.md`](anket.md) | Participant: SUS, LearnLens items, open questions | Turkish |
| [`answer_key.json`](answer_key.json) | Analysis: correct options and group plan | — |
| [`responses_template.csv`](responses_template.csv) | Data entry template | — |
| [`analyze.py`](analyze.py) | Scoring, statistics and report | — |

Every test item is answered by the sample material; a test checks that the
key matches the printed forms. Don't show participants this folder (it
contains the key).

## Entering the data

Copy `responses_template.csv` to `pilot_study/data/responses.csv` (the
`data/` folder is git-ignored, so raw answers are never committed by
accident). One row per participant:

| Columns | Values |
|---|---|
| `participant_id` | code only, e.g. `P07` — never a name |
| `group` | `G1` … `G4` |
| `pre_k1` … `pre_k6`, `pre_h1` … `pre_h6` | letter marked on the pre-test (`A`–`E`, empty if unanswered) |
| `post_k1` … `post_h6` | the same for the post-test |
| `sus1` … `sus10`, `l1` … `l6` | `1`–`5` |
| `preference` | `learnlens`, `materials` or `same` |
| `notes` | observations: errors, wrong answers of the app, where the participant got stuck |

Enter the letters exactly as marked; the script knows from the group which
form was the pre- and which the post-test. `E` and empty answers count as
wrong.

## Analysis

```powershell
python pilot_study/analyze.py
```

It validates the data (and refuses to run on invalid values, listing each
one), then writes `pilot_study/results/pilot_results.md` and `.json`:

- pre/post score, gain and normalized gain `(post − pre) / (6 − pre)` per
  condition;
- the **paired** comparison of each participant's LearnLens gain with their
  materials-only gain: mean and median difference, how many gained more with
  which, an **exact Wilcoxon signed-rank test** (all sign assignments are
  enumerated, so it is exact for small samples and with ties) and the
  rank-biserial correlation as effect size;
- gain per topic, SUS score (0–100; 68 is the usual average), the Likert
  items, the preference counts and the proportion correct per test item;
- the limitations of the design.

## Ethics

Participation is voluntary and anonymous; consent forms are stored apart from
the answers, and the app needs no personal data. If the results are to be
published (paper, thesis, public report beyond the project), ask your
university's ethics committee whether approval is needed **before** running
the study — approval cannot be obtained afterwards.

## Possible extension

A delayed post-test 3–7 days later (the other form again) would measure
retention, which is what LearnLens' spaced repetition is meant to improve.
