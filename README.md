# Ranking model distillation

Built and measured by [Coreferent](https://www.coreferent.com): how much a small search model gains from copying a large judge model, and how much faster it answers. Write-up: [coreferent.com/work/ranking-model-distillation](https://www.coreferent.com/work/ranking-model-distillation). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository shows the teacher and student pattern for search ranking. A large cross-encoder reranker (the
teacher) reads each query together with each candidate document and judges how relevant it is. A small embedding
model (the student) is then trained to copy those judgements, so that search quality rises without paying for the
large model on every search. Everything here runs on a laptop, uses public data under licences that allow commercial
use, and every number below comes from the scripts in this repository.

<!-- headline:start -->
On the 300 human-labelled SciFact test queries, nDCG@10 went from 70.1% before distillation to 71.7% after, against 76.5% for the untrained student with the teacher reranking its top 100. The distilled student answers 126.4 queries per second one at a time, about 258 times the 0.49 queries per second of the pipeline that runs the teacher on every search, measured side by side on the same machine.
<!-- headline:end -->

## Results

<!-- results:start -->
| System | nDCG@10 (%) | MRR@10 (%) | Recall@100 (%) | Queries per second | Median latency (ms) |
|---|---:|---:|---:|---:|---:|
| Student before training (bge-small-en-v1.5) | 70.1 | 66.7 | 95.0 | 117.57 | 8 |
| Student after distillation (1 epoch) | 71.4 | 68.3 | 94.2 | not timed (same model size) |  |
| Student after distillation (2 epochs, picked on dev) | 71.7 | 68.9 | 93.5 | 126.43 | 8 |
| Reference: untrained student, then the teacher reranks its top 100 | 76.5 | 73.0 | 95.0 | 0.49 | 2036 |

Quality is measured on all 300 SciFact test queries and their human relevance labels, retrieving from all 5,183 abstracts. Speed is one query at a time with the corpus already encoded, the systems interleaved query by query so they share the same conditions: 100 test queries for the students and 30 for the reference, on a laptop GPU shared with other jobs, so the ratio between rows means more than the absolute figures. Recall@100 is the same for the untrained student and the reference because reranking only reorders the same 100 abstracts. Which trained student the headline reports was decided by dev nDCG@10, not by these test figures. An earlier full run of the same training, identical except that it held all activations in memory instead of recomputing them (files in `results/first_run/`), gave test nDCG@10 of 71.7% against 71.4% for 1 epoch and 72.3% against 71.7% for 2 epochs, with the same seed. Treat differences of that size between rows as noise.
<!-- results:end -->

### Learning curve

The same training run on nested subsets of the training queries. Each smaller subset is contained in the larger one.

<!-- curve:start -->
| Share of training queries | Training queries | Teacher-scored pairs seen | Training time (minutes) | Dev nDCG@10 (%) | Test nDCG@10 (%) |
|---:|---:|---:|---:|---:|---:|
| 0% (untrained) | 0 | 0 | 0 | 74.5 | 70.1 |
| 25% | 177 | 2,832 | 0.7 | 74.8 | 70.5 |
| 50% | 354 | 5,664 | 1.6 | 75.8 | 71.0 |
| 100% | 708 | 11,328 | 3.3 | 76.8 | 71.4 |
<!-- curve:end -->

### Choosing the teacher

Measured on dev queries only. The test queries play no part in any choice.

<!-- teacher:start -->
| Candidate teacher | Dev nDCG@10 (%) | Pairs scored per second |  |
|---|---:|---:|---|
| Student alone (no reranking) | 74.5 |  |  |
| `mixedbread-ai/mxbai-rerank-base-v2` | 78.4 | 5.2 |  |
| `Alibaba-NLP/gte-reranker-modernbert-base` | 77.8 | 11.9 | chosen |
| `BAAI/bge-reranker-v2-m3` | 77.8 | 10.5 |  |
| `BAAI/bge-reranker-base` | 75.2 | 20.4 |  |

Each candidate reranks the untrained student's top 20 for the 100 dev queries. The rule: the best dev nDCG@10 among candidates that beat the student by at least 1.0 points and score at least 10 pairs per second.
<!-- teacher:end -->

### Setup

<!-- setup:start -->
| Item | Value |
|---|---|
| Corpus | 5,183 abstracts |
| Training queries (text only; their labels are never read) | 708 |
| Training queries dropped because their text matches a dev or test query | 1 |
| Dev queries (held out of the train split; used to pick the teacher) | 100 |
| Test queries (human labels; used only for the final measurement) | 300 with 339 relevance labels |
| Teacher | `Alibaba-NLP/gte-reranker-modernbert-base` |
| Candidates per training query (student top 10 plus BM25 top 10, merged) | 16.3 on average |
| Query and abstract pairs scored by the teacher for training | 11,524 in 9.3 minutes |
| Training lists (teacher's top abstract plus 7 others) | 1,416 |
| Student training | 90 steps, batch 32, 2 epochs, 6.5 minutes |
| Teacher pairs scored to rerank the test set | 30,000 at 14 per second |
<!-- setup:end -->

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and about 3 GB of free disk space for the models and the dataset. The
scripts use the Apple GPU through PyTorch MPS when it is there and the CPU otherwise. No account or token is needed.

```sh
uv sync
uv run pytest                    # the tests for metrics, splitting, mining and the loss run in a few seconds
RMD_SMOKE=1 scripts/run_all.sh   # the whole pipeline on a small slice, to check that everything works
scripts/run_all.sh               # the full run
```

`scripts/run_all.sh` runs one script per stage, and you can run any stage on its own:

1. `scripts/prepare_data.py` downloads SciFact and fixes the train, dev and test splits.
2. `scripts/choose_teacher.py` compares the candidate teachers on dev queries and records the choice.
3. `scripts/baseline.py` measures the untrained student and the reference pipeline with the teacher reranking.
4. `scripts/mine.py` retrieves candidates for each training query and has the teacher score them.
5. `scripts/train.py --fraction 1.0` trains the student on the teacher's scores.
6. `scripts/evaluate.py --fraction 1.0` measures the trained student exactly as the untrained one was measured.
   The run script repeats stages 5 and 6 for 25% and 50% of the training queries, and once with `--epochs 2`.
7. `scripts/speed.py` times the untrained student, the trained student and the reference pipeline side by side.
8. `scripts/make_tables.py` writes the tables in this README from `results/*.json`.

The full run took us about one and a half hours, most of it the teacher scoring query and abstract pairs; the
table below has each stage. On a GPU that is not shared with other jobs it should be faster. The highest memory
reading of any stage is in the note under the table.

<!-- timing:start -->
| Stage | Minutes |
|---|---:|
| Prepare data | 0.2 |
| Choose the teacher | 15.5 |
| Baseline and reference | 40.8 |
| Mine and score training data | 10.3 |
| Train on 25% | 0.9 |
| Evaluate 25% | 0.4 |
| Train on 50% | 1.9 |
| Evaluate 50% | 0.4 |
| Train on 100% | 3.6 |
| Evaluate 100% | 0.5 |
| Train on 100%, 2 epochs | 6.6 |
| Evaluate 100%, 2 epochs | 0.4 |
| Speed, interleaved | 1.8 |
| Total | 83.4 |

Wall-clock time of our run, on Apple M3 Max with the GPU shared with other jobs. The highest memory reading of any stage was 8.9 GB.
<!-- timing:end -->

The trained models and the teacher's scores are written to `work/`, which is not committed because the models are
larger than the 20 MB we allow in the repository. Running the stages again regenerates them.

## How it works

**The data.** SciFact is a set of scientific claims, each paired with the research abstracts that support or
refute it, labelled by experts. We use the claim as the search query and the 5,183 abstracts as the corpus. The test
set is BEIR's SciFact test split, with its human relevance labels. SciFact has no dev split, so a fixed, seeded
sample of 100 queries from the train split becomes the dev set. The remaining train queries are used as text only:
their human labels are never read, because in a real project the point of distillation is that you have queries
but no labels. Training queries whose text matches a dev or test query are removed (one was) so no held-out question
leaks into training.

**Choosing the teacher.** A teacher is only useful if it ranks clearly better than the student, so the first step
compares four open rerankers on the dev queries. Each reranks the untrained student's top 20, and we keep the one
with the best dev nDCG@10 among those that beat the student by at least one point and are fast enough to score the
training data inside the compute budget. The fastest candidate barely beat the student, and the strongest one was too
slow on this machine, which is why the rule weighs both. We left out the popular MS MARCO cross-encoders because the
MS MARCO data they were trained on is licensed for non-commercial research only.

**Building the training data without labels.** For each training query, the untrained student and BM25 each
retrieve their top 10 abstracts, and the merged list goes to the teacher. Using two different retrievers gives
candidates that look relevant in different ways, which are the hard cases the student needs to learn from. From each
query's scored candidates we build two training lists of eight abstracts: the teacher's favourite, plus seven drawn
at random from the rest, so each list holds close calls and clear misses together.

**The loss.** We train with a listwise KL divergence, which asks the student's softmax over the eight abstracts to
match the teacher's softmax over the same eight. We chose it over MarginMSE because it uses the whole ranking at once
rather than one positive against one negative, and because it only needs the teacher's scores to be meaningful
relative to each other within a list, which suits a cross-encoder whose raw scores are not calibrated across queries.
The student scores with cosine similarity, which lives between minus one and one, so it needs a small temperature
(0.05) to express a sharp ranking. sentence-transformers' `DistillKLDivLoss` multiplies the loss by the student
temperature squared, which suits temperatures of one or more but at 0.05 shrinks every gradient about twentyfold;
our small subclass in `src/rmd/loss.py` removes that factor, and a test checks the result against a hand-computed
value.

**Measuring.** The untrained student, the trained student and the reference pipeline are all measured the same way:
full-corpus retrieval for every test query, nDCG@10, MRR@10 and recall@100 from our own metric code (tested against
hand-computed values). Speed is measured one query at a time with the corpus already encoded, because that is what
one search costs in production. The three systems are timed in a separate stage, interleaved query by query, because
timings taken an hour apart on a shared GPU are not comparable.

**One variation, judged on dev.** The main setting trains for one epoch. We also trained for two epochs and let the
dev queries decide which run the headline reports. The test figures for both are in the table, and neither was
used to choose anything.

## What this does not show

- The gain is modest. The trained student recovers only part of the gap between the untrained student and the
  reference pipeline on test, and a larger part of it on dev. With 708 training queries the student sees only
  11,328 teacher-scored pairs, and the learning curve is still rising at 100%, so more unlabelled queries would
  probably help; SciFact has no more queries to try that with.
- Recall@100 dropped slightly after training. One likely reason: every training list holds only abstracts that the
  two retrievers already ranked in their top 10, so training sharpens the top of the ranking and never shows the
  student the rest of the corpus. A loss that also used in-batch negatives might keep recall; we did not test that.
- One dataset, one student, one teacher and one seed. We did not tune on the test set and did not measure how much
  the results move between seeds. Two full runs with the same seed differed by up to 0.6 points on test (see the
  note under the results table), so a difference of a point or less should not be read as real.
- SciFact is small: 300 test queries over 5,183 abstracts, and only 708 training queries. A real deployment
  usually has far more unlabelled queries, which is where this method has the most to work with.
- The base student was already trained on large public retrieval collections, and we do not know whether SciFact's
  training claims were among them.
- The speeds come from a laptop GPU that was shared with other jobs during the run. The ratio between the student
  and the reranking pipeline is the meaningful figure, not the absolute queries per second.
- The reference pipeline reranks the untrained student's top 100. A trained first stage with a reranker on top would
  likely score higher still; this project measures what you get without paying for the reranker at search time.
- Public data only. A private corpus needs its own teacher check, because a reranker that beats the student on
  scientific abstracts may not beat it on, say, legal contracts.

## Built on

- [sentence-transformers](https://github.com/huggingface/sentence-transformers), Apache-2.0: the student, the
  cross-encoder wrapper and the trainer.
- [transformers](https://github.com/huggingface/transformers), Apache-2.0, and
  [accelerate](https://github.com/huggingface/accelerate), Apache-2.0.
- [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause style licence, with the MPS backend on Apple silicon.
- [datasets](https://github.com/huggingface/datasets), Apache-2.0.
- [bm25s](https://github.com/xhluca/bm25s), MIT, with [PyStemmer](https://github.com/snowballstem/pystemmer), MIT
  and BSD-3-Clause.
- [NumPy](https://github.com/numpy/numpy), BSD-3-Clause.
- Student: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
- Chosen teacher: [Alibaba-NLP/gte-reranker-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base),
  Apache-2.0.
- Other candidate teachers: [mixedbread-ai/mxbai-rerank-base-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v2),
  Apache-2.0; [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), Apache-2.0;
  [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base), MIT.
- Dataset: [SciFact](https://github.com/allenai/scifact) by Wadden et al. (claims and labels CC BY 4.0, abstracts
  from S2ORC under ODC-By 1.0), in the [BEIR](https://github.com/beir-cellar/beir) packaging on Hugging Face
  ([BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact),
  [BeIR/scifact-qrels](https://huggingface.co/datasets/BeIR/scifact-qrels)).

Full licence notes and the attribution the dataset asks for are in `NOTICE.md`.

## Licence

The code in this repository is released under the MIT licence; see `LICENSE`. Models and data keep their own
licences, listed in `NOTICE.md`.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
