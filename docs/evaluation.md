# Evaluation report

Measured December 7, 2026 on a local Apple M4 with Ollama 0.11.10, `all-minilm` for embeddings, and `qwen2.5:3b` at temperature 0 for evidence selection. The private assessment supplied 12 Markdown files; only the 11 current logical documents were indexed. The subsection index had 236 chunks; the chapter index had 67. The answer key was used only for grading, never indexing or inference.

## Assessment questions

- **Answer and required citation(s): 25/35 (71.4%).** In the same run, 27/35 answers contained all required facts, and 29/35 cited the required section(s). When also requiring no extra citations outside the answer key's target list, 17/35 passed both.
- **Identical abstentions: 9/9.** Every absent or inaccessible question returned `I don't know` with an empty citation list.
- **Combined: 34/44.** Cases scored as `any` used the general key's access scope. There were no inference errors in this run.

Answer content was manually reviewed per response against the key, including required qualifiers. A replay bound the review decisions to fingerprints of the captured responses; citation coverage was computed separately by matching the document, version, and section. Additional true background did not make an otherwise complete answer wrong. For precision, the stricter score separately penalizes any citation outside the answer key's alternatives. No private prompts, source excerpts, responses, or fingerprints are published.

The missed cases were Q3, Q7, Q8, Q13, Q16, Q18–Q20, Q30, and Q33. For example, Q16 returned the right facts but cited an FAQ instead of the required policy subsection. Q18 omitted the repayment deadline, and Q33 answered only one of the two requested reporting deadlines. The top-five hit rate exceeded answer accuracy, so the main improvement opportunity is selecting evidence that covers every part of a question, not simply retrieving more chunks.

## Chunk-size comparison: Q15–Q35

- **Chapter chunks:** the relevant chapter appeared in the top five for 21/21 questions. All required chapters appeared for 20/21 multi-part or single-part cases. Exact numbered subsection hits and citations were 0/21 by design: this baseline did not store subsection anchors as retrieval metadata.
- **Subsection chunks:** the relevant chapter and all required numbered subsections appeared in the top five for 21/21 questions. The answer cited every required numbered subsection for 18/21 (85.7%). Q16, Q30, and Q33 missed the required subsection citation.

Both variants used the same models, document revisions, access scope, and reranker. The chapter-level Hit@5 is directly comparable; the exact subsection result measures the benefit of preserving finer citation metadata alongside the model's evidence selection. The test corpus is small and not representative of a production index.

## Verification at the API boundary

**Six of six boundary regressions passed** against the actual assessment index: cross-team search returned no protected result, inaccessible and absent direct lookups matched, a claim in a question did not change team, quarantined content was unavailable through MCP and did not produce an answer, and missing/invalid/revoked keys returned `401` on `/ask` and each MCP tool. The scope counts were General **5**, Finance **8**, and HR **8** with only the current leave policy revision. All **40** test operations produced redacted audit events. In a 10-pair spot check the median lookup times were 5.24 ms for inaccessible and 6.96 ms for absent; the response and status matched, but these timings are not a formal side-channel guarantee.

The public demo also passed four Postman assertions against a live local API and a stdio bridge check through the official MCP SDK. The bridge check verifies protocol behavior, not a signed-in Claude Desktop session.

## Reproduce

Follow [the README](../README.md#run-tests-and-evaluate-the-private-corpus) to build the two indexes and run `eval.run score`, `eval.run compare`, and `eval.verify_boundaries`. The automatic answer grader marks ambiguous material for review instead of assuming it is correct. The runner accepts a local `--reviews` manifest with an `answer_pass` decision and exact response fingerprint per case (`--review-fingerprints` emits those fingerprints for matching). Keep your key, private reviews, and raw evidence outside Git.
