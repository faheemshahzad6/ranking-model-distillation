# Third-party notices

This repository's own code is released under the MIT licence (see `LICENSE`). It does not include any third-party
code, model weights or data. The scripts download the models and the dataset below from Hugging Face at run time,
and each stays under its own licence.

## Dataset

SciFact, by Wadden et al., Allen Institute for AI.
Source: https://github.com/allenai/scifact. Copy used: the BEIR packaging on Hugging Face,
https://huggingface.co/datasets/BeIR/scifact and https://huggingface.co/datasets/BeIR/scifact-qrels.

- Claims and relevance annotations: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), per the
  `LICENSE.md` of the original repository.
- Abstracts: part of the Semantic Scholar S2ORC dataset, ODC-By 1.0
  (https://opendatacommons.org/licenses/by/1-0/), per the same file.
- The BEIR copies on Hugging Face are tagged CC BY-SA 4.0. The `allenai/scifact` copy on Hugging Face is tagged
  CC BY-NC 2.0, which disagrees with the original repository; we follow the licence file of the original repository.

Attribution: David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan and Hannaneh
Hajishirzi. "Fact or Fiction: Verifying Scientific Claims." EMNLP 2020. BEIR packaging: Nandan Thakur, Nils Reimers,
Andreas Rücklé, Abhishek Srivastava and Iryna Gurevych. "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of
Information Retrieval Models." NeurIPS 2021 Datasets and Benchmarks.

## Models

| Model | Role | Licence |
|---|---|---|
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Student | MIT |
| [mixedbread-ai/mxbai-rerank-base-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v2) | Candidate teacher | Apache-2.0 |
| [Alibaba-NLP/gte-reranker-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) | Candidate teacher | Apache-2.0 |
| [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Candidate teacher | Apache-2.0 |
| [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | Candidate teacher | MIT |

Licences as stated on each model card on 9 December 2026.

## Libraries

| Library | Licence |
|---|---|
| [sentence-transformers](https://github.com/huggingface/sentence-transformers) 6.3.0 | Apache-2.0 |
| [transformers](https://github.com/huggingface/transformers) 5.27.0 | Apache-2.0 |
| [accelerate](https://github.com/huggingface/accelerate) 1.16.0 | Apache-2.0 |
| [datasets](https://github.com/huggingface/datasets) 5.2.0 | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) 2.15.0 | BSD-3-Clause style (see its licence file) |
| [bm25s](https://github.com/xhluca/bm25s) 0.3.17 | MIT |
| [PyStemmer](https://github.com/snowballstem/pystemmer) 3.1.0 | MIT and BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) 2.5.5 | BSD-3-Clause |
| [pytest](https://github.com/pytest-dev/pytest) 9.2.0 (development) | MIT |
| [Ruff](https://github.com/astral-sh/ruff) 0.17.6 (development) | MIT |
