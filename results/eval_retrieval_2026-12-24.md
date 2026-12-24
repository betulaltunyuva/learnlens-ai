# LearnLens evaluation — 2026-12-24T10:57:16

- Test set: `sample_materials/evaluation_testset_extended.json` (33 cases)
- Answer model: `gemini-3.5-flash-lite`, judge model: not used (retrieval only), embeddings: `gemini-embedding-2`

## Retrieval (expected source in the top results)

| Cases | hit@1 | hit@3 | hit@6 | MRR |
|---|---|---|---|---|
| 27 | 93% | 100% | 100% | 0.963 |

Small test sets give rough estimates, not general accuracy claims; RAGAS scores also vary between runs and judges.
