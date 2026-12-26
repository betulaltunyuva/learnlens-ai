import csv
import importlib.util
import json
import os
import random
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PILOT = os.path.join(ROOT, "pilot_study")

spec = importlib.util.spec_from_file_location("pilot_analyze", os.path.join(PILOT, "analyze.py"))
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

KEY = analyze.load_key(os.path.join(PILOT, "answer_key.json"))


def answers(form, topic, n_correct):
    """Six answers with the first n_correct right and the rest 'E' (don't know)."""
    correct = KEY[form][topic]
    return correct[:n_correct] + ["E"] * (6 - n_correct)


def make_row(pid, group, ll_pre, ll_post, mat_pre, mat_post, sus=None, likert=None, preference="learnlens"):
    g = KEY["groups"][group]
    scores = {
        g["learnlens_topic"]: (ll_pre, ll_post),
        next(t for t in analyze.TOPICS if t != g["learnlens_topic"]): (mat_pre, mat_post),
    }
    row = {"participant_id": pid, "group": group, "preference": preference, "notes": ""}
    for topic, (pre, post) in scores.items():
        for phase, form, n in (("pre", g["pre_form"], pre), ("post", g["post_form"], post)):
            for column, value in zip(analyze.answer_columns(phase, topic), answers(form, topic, n)):
                row[column] = value
    for i, value in enumerate(sus or [4, 2, 4, 2, 4, 2, 4, 2, 4, 2], start=1):
        row[f"sus{i}"] = str(value)
    for i, value in enumerate(likert or [5, 4, 4, 3, 4, 5], start=1):
        row[f"l{i}"] = str(value)
    return row


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=analyze.expected_columns())
        writer.writeheader()
        writer.writerows(rows)


def test_answer_key_matches_every_form_and_group():
    for form in ("form_1", "form_2"):
        for topic in analyze.TOPICS:
            assert len(KEY[form][topic]) == 6 and set(KEY[form][topic]) <= set("ABCD")
    assert {g["learnlens_topic"] for g in KEY["groups"].values()} == set(analyze.TOPICS)
    # every group sees both forms, once as pre- and once as post-test
    for g in KEY["groups"].values():
        assert {g["pre_form"], g["post_form"]} == {"form_1", "form_2"}


def test_answer_key_agrees_with_the_printed_forms():
    """The key letter must point to the option that is written as the right answer."""
    expected_fragments = {
        ("form_1", "kmeans"): ["(SSE)", "3 ve 18", "yalnızca azaltabildiği", "her zaman azaldığı",
                               "ortalama olarak", "yerel minimuma"],
        ("form_1", "hier"): ["kendi başına", "en yakın iki", "küresel kümeler", "birleştirildiği uzaklığı",
                             "Tam uzaklık matrisine", "Sıfır"],
        ("form_2", "kmeans"): ["ortalaması olarak", "{2, 4, 10} ve {12, 20, 30}", "yerel bir minimuma",
                               "K'ya karşı SSE", "yaklaşık küresel", "Başlangıç merkezlerini"],
        ("form_2", "hier"): ["Tek bir küme kaldığında", "en uzak iki", "zincir şeklinde",
                             "yükseklikten kesilir", "örneklem üzerinde", "simetrik"],
    }
    for (form, topic), fragments in expected_fragments.items():
        text = open(os.path.join(PILOT, f"test_form_{form[-1]}.md"), encoding="utf-8").read()
        section = text.split("## Bölüm 2")[0 if topic == "kmeans" else 1]
        blocks = re.split(r"\*\*[KH]\d\.\*\*", section)[1:]
        assert len(blocks) == 6
        for block, letter, fragment in zip(blocks, KEY[form][topic], fragments):
            line = next(line for line in block.splitlines() if line.startswith(f"- {letter})"))
            assert fragment in line, (form, topic, line)


def test_template_has_the_expected_header():
    header = open(os.path.join(PILOT, "responses_template.csv"), encoding="utf-8").readline().strip()
    assert header.split(",") == analyze.expected_columns()


def test_scoring_maps_conditions_through_the_groups():
    row = make_row("P02", "G2", ll_pre=1, ll_post=5, mat_pre=2, mat_post=3)
    result = analyze.score_participant(row, KEY)
    assert result["learnlens_topic"] == "hier"
    assert result["learnlens"] == {"topic": "hier", "pre": 1, "post": 5, "gain": 4, "normalized_gain": 0.8}
    assert result["materials"]["topic"] == "kmeans" and result["materials"]["gain"] == 1
    assert result["gain_difference"] == 3
    assert result["sus"] == 75.0


def test_blank_and_dont_know_count_as_wrong_and_lowercase_is_accepted():
    row = make_row("P01", "G1", 3, 3, 3, 3)
    row["pre_k1"] = KEY["form_1"]["kmeans"][0].lower()
    row["pre_k2"] = ""
    assert analyze.score_topic(row, "pre", "kmeans", "form_1", KEY)[:3] == [True, False, True]


def test_sus_scoring_extremes():
    best = {f"sus{i}": ("5" if i % 2 else "1") for i in range(1, 11)}
    worst = {f"sus{i}": ("1" if i % 2 else "5") for i in range(1, 11)}
    assert analyze.sus_score(best) == 100.0 and analyze.sus_score(worst) == 0.0
    assert analyze.sus_score({**best, "sus3": ""}) is None


def test_normalized_gain():
    assert analyze.normalized_gain(2, 4) == 0.5
    assert analyze.normalized_gain(4, 2) == -1.0
    assert analyze.normalized_gain(6, 6) is None


def test_exact_wilcoxon_small_cases():
    # all 5 positive, distinct: only the two extreme sign patterns of 32 are as extreme
    result = analyze.wilcoxon_signed_rank([1, 2, 3, 4, 5])
    assert result["p_value"] == pytest.approx(2 / 32)
    assert result["rank_biserial"] == 1.0
    assert analyze.wilcoxon_signed_rank([0, 0])["p_value"] is None
    tied = analyze.wilcoxon_signed_rank([1, 1, -1, 2, 0])
    assert tied["n_nonzero"] == 4 and tied["w_minus"] == 2.0


def test_exact_wilcoxon_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = random.Random(7)
    for _ in range(20):
        n = rng.randint(4, 12)
        # distinct non-zero absolute values (no tied ranks): scipy's exact case
        diffs = [v * rng.choice((-1, 1)) for v in rng.sample(range(1, 31), n)]
        ours = analyze.wilcoxon_signed_rank(diffs)["p_value"]
        theirs = stats.wilcoxon(diffs, method="exact").pvalue
        assert ours == pytest.approx(theirs), diffs


def test_validation_reports_every_problem():
    good = make_row("P01", "G1", 1, 4, 1, 2)
    bad = make_row("P01", "G1", 1, 4, 1, 2)
    bad["group"] = "G9"
    bad["pre_k1"] = "F"
    bad["sus1"] = "7"
    bad["preference"] = "both"
    errors = analyze.validate([good, bad], KEY)
    text = "\n".join(errors)
    assert "appears twice" in text and "group must be" in text
    assert "pre_k1 must be A-E" in text and "sus1 must be 1-5" in text and "preference must be" in text
    assert analyze.validate([good], KEY) == []


def test_end_to_end_report(tmp_path):
    rows = [
        make_row("P01", "G1", 2, 5, 2, 3),
        make_row("P02", "G2", 1, 5, 2, 4),
        make_row("P03", "G3", 3, 5, 3, 3, preference="same"),
        make_row("P04", "G4", 2, 4, 1, 3, preference="materials"),
    ]
    data = tmp_path / "responses.csv"
    write_csv(data, rows)
    out = tmp_path / "results"
    assert analyze.main(["--data", str(data), "--out", str(out)]) == 0

    result = json.loads((out / "pilot_results.json").read_text(encoding="utf-8"))
    summary = result["summary"]
    assert summary["n"] == 4 and summary["groups"] == {"G1": 1, "G2": 1, "G3": 1, "G4": 1}
    assert summary["paired"]["learnlens_higher"] == 3 and summary["paired"]["equal"] == 1
    assert summary["learnlens"]["gain_mean"] == pytest.approx(2.75)
    assert summary["materials"]["gain_mean"] == pytest.approx(1.25)
    assert summary["preference"] == {"learnlens": 2, "materials": 1, "same": 1}

    report = (out / "pilot_results.md").read_text(encoding="utf-8")
    assert "Exploratory only" in report and "Participants: **4**" in report
    assert "Exact Wilcoxon signed-rank test" in report


def test_main_refuses_invalid_or_missing_data(tmp_path, capsys):
    assert analyze.main(["--data", str(tmp_path / "missing.csv"), "--out", str(tmp_path)]) == 1
    data = tmp_path / "responses.csv"
    row = make_row("P01", "G1", 1, 2, 1, 2)
    row["post_h3"] = "Z"
    write_csv(data, [row])
    assert analyze.main(["--data", str(data), "--out", str(tmp_path / "r")]) == 2
    assert "post_h3 must be A-E" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()
