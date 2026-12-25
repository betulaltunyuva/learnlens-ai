# LearnLens evaluation — 2026-12-25T10:56:14

- Test set: `sample_materials/evaluation_testset_extended.json` (33 cases)
- Answer model: `gemini-3.5-flash-lite`, judge model: not used (retrieval only), embeddings: `gemini-embedding-2`

## Retrieval (expected source in the top results)

The app uses `hybrid`; the other modes are shown for comparison (same material, same embeddings).

| Mode | Cases | hit@1 | hit@3 | hit@6 | MRR |
|---|---|---|---|---|---|
| hybrid | 27 | 85% | 100% | 100% | 0.926 |
| dense | 27 | 85% | 100% | 100% | 0.926 |
| keyword | 27 | 67% | 93% | 100% | 0.815 |

hybrid: expected source not first for `slide_01` (2), `pdf_05` (2), `video_02` (2), `video_03` (2)

dense: expected source not first for `pdf_05` (2), `video_02` (2), `video_03` (2), `video_05` (2)

keyword: expected source not first for `slide_01` (4), `slide_13` (2), `slide_14` (2), `slide_15` (4), `pdf_01` (2), `pdf_05` (2), `video_01` (2), `video_02` (2), `video_03` (2)

Small test sets give rough estimates, not general accuracy claims; RAGAS scores also vary between runs and judges.
