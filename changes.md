
# Implementation and Modification Log

## 1. Project Information

- Course: Deep Learning NLP
- Project: Next-Word Prediction Using Statistical and Neural Language Models
- Dataset: Universal Dependencies English Web Treebank
- Programming language: Python
- Development environment: Visual Studio Code

## 2. Project Implementation

The project was developed using Python and existing
machine learning and natural language processing libraries.

The implementation consists of the following components.

### 2.1 Data Inspection and Preprocessing

- CoNLL-U dataset parsing.
- Sentence and token statistics.
- Duplicate sentence analysis.
- Document-level overlap verification.
- Selective duplicate removal.
- Unicode normalization and lowercasing.
- Numeric and URL token normalization.
- Preservation of punctuation and token order.

### 2.2 Vocabulary Construction

- Training-only vocabulary construction.
- Minimum frequency threshold comparison.
- Unknown-token ratio analysis.
- Special-token configuration.
- Token-to-ID mapping.
- Sentence encoding and prediction-target preparation.

### 2.3 Statistical Language Models

- Unigram maximum likelihood estimation.
- Bigram and Trigram language modeling.
- Add-k and Laplace smoothing.
- Validation-based smoothing coefficient selection.
- N-gram sparsity analysis.
- Interpolated N-gram probability estimation.
- Validation-based interpolation weight selection.

### 2.4 Neural Language Models

- Feedforward neural language model implementation.
- Two-token context representation.
- Trainable embedding layer.
- Cross-entropy loss and Adam optimization.
- Validation-based early stopping.
- Model checkpoint saving and loading.
- Word2Vec Skip-gram embedding initialization.
- Embedding norm rescaling.
- Comparison of random and pretrained initialization.

### 2.5 Statistical Reranking

- Neural Top-10 candidate generation.
- Neural and statistical probability fusion.
- Validation-based fusion weight selection.
- Candidate reranking without additional model training.
- Analysis of improved and degraded predictions.

### 2.6 Evaluation and Demonstration

- Cross-entropy and perplexity evaluation.
- Top-1 and Top-5 accuracy.
- Recall@10 and Mean Reciprocal Rank.
- Seen and unseen N-gram generalization analysis.
- Target-frequency-based error analysis.
- Qualitative interpretation of ten prediction cases.
- Five self-created prediction demonstrations.
- Interactive next-word prediction program.

## 3. Major Modifications and Extensions

### 3.1 Selective Duplicate Handling

Instead of removing every repeated sentence,
duplicate sequences were analyzed according to
their length and inferred document origin.

Common short expressions were retained to preserve
natural language frequency patterns.

### 3.2 Vocabulary Threshold Comparison

Multiple minimum frequency thresholds were evaluated
before selecting a threshold of 2.

This allowed vocabulary size and unknown-token
coverage to be considered together.

### 3.3 Extended Statistical Baselines

The statistical baseline was extended from Unigram
to Bigram, Trigram, and Interpolated N-gram models.

This extension enabled a direct comparison of
N-gram order, sparsity, smoothing, and generalization.

### 3.4 Word2Vec Initialization

The randomly initialized neural language model
(Model B) was extended through Word2Vec embedding
initialization (Model C).

The neural architecture and training settings
were kept constant to isolate the initialization
strategy.

### 3.5 Statistical Reranking

An additional ablation experiment was implemented
to evaluate statistical reranking of Model C
predictions.

The reranking procedure does not introduce
a separately trained language model.

### 3.6 Extended Evaluation

In addition to overall prediction performance,
the project evaluates model behavior according to
context familiarity and target-word frequency.

An interactive prediction program was also
implemented for qualitative demonstrations.

## 4. External Resources

### Dataset

Universal Dependencies English Web Treebank

https://github.com/UniversalDependencies/UD_English-EWT

### Methodological References

- Silveira et al. (2014).
  A Gold Standard Dependency Corpus for English.

  https://aclanthology.org/L14-1067/

- Bengio et al. (2003).
  A Neural Probabilistic Language Model.

  https://www.jmlr.org/papers/v3/bengio03a.html

- Mikolov et al. (2013).
  Efficient Estimation of Word Representations
  in Vector Space.

  https://arxiv.org/abs/1301.3781

These publications were used as methodological
references rather than as experiments to be
reproduced directly.

### External Libraries

- conllu: CoNLL-U dataset parsing.
- NumPy: Numerical computation.
- Pandas: Data analysis and result management.
- Matplotlib: Experimental visualization.
- PyTorch: Neural language model implementation.
- Gensim: Word2Vec training.
- SciPy: Scientific computing and supporting operations.

## 5. AI Assistance Disclosure

ChatGPT was used as an AI-assisted
development and learning tool throughout the project.

AI assistance included:

- Explanation of language modeling concepts.
- Revision of Python implementation code.
- Regeneration of the implementation code where necessary.
- Debugging and troubleshooting assistance.
- Assistance with interpreting experimental results.
- Assistance with repository preparation.

I participated in methodological decisions,
made implementation choices, examined experimental
outputs, and selected custom prediction examples.

The reported experimental metrics were obtained
from locally executed project scripts.


## 6. Reproducibility and Configuration

The project includes:

- Python implementation scripts.
- Dependency requirements.
- Saved vocabulary and token mappings.
- Experimental configuration files.
- Evaluation result files.
- Performance visualizations.
- Qualitative error analysis.
- Interactive prediction demonstrations.
- Installation and execution instructions.

Raw datasets, generated datasets, trained model
checkpoints, virtual environments, and detailed
event-level logs are excluded from the repository.

Model checkpoints can be regenerated using
the provided training scripts.

Dependency resolution was checked successfully
using pip dry-run.

Complete reproduction in a fresh environment
has not yet been verified.


## 7. Dataset Privacy and Vocabulary Submission

A preliminary privacy check identified 15 email-like
tokens in the original vocabulary.

A separate public vocabulary export was implemented
to replace these tokens with unique placeholders
while preserving their original token IDs.

The original vocabulary and experimental artifacts
remain unchanged.

The public vocabulary is intended for documentation
and submission rather than model execution.

The original vocabulary can be regenerated using
the provided vocabulary construction script.

This procedure addresses detected email-like tokens
but does not constitute a comprehensive privacy audit.

