
# Next-Word Prediction Using Statistical and Neural Language Models

### Word2Vec Initialization and Statistical Reranking

Deep Learning NLP — Final Project

## 1. Project Overview

This project implements and compares statistical and neural
language models for next-word prediction using the Universal
Dependencies English Web Treebank (UD English EWT).

The project explores the data sparsity problem in conventional
N-gram language models and evaluates the effectiveness of
smoothing, interpolation, neural language modeling, Word2Vec
initialization, and statistical reranking.

An interactive next-word prediction system is also implemented
to demonstrate the performance of the models on user-created
input sentences.

## 2. Project Objectives

- Implement Unigram, Bigram, Trigram, and Interpolated
  N-gram language models.
- Examine the relationship between N-gram order and data sparsity.
- Evaluate the effectiveness of smoothing and interpolation.
- Implement a feedforward neural language model.
- Compare random embedding initialization with Word2Vec initialization.
- Evaluate model performance on seen and unseen word combinations.
- Investigate the effectiveness of statistical reranking.
- Analyze prediction errors and model limitations.
- Implement an interactive next-word prediction system.

## 3. Dataset

### Universal Dependencies English Web Treebank

- Dataset: UD English EWT
- Release: r2.15
- Source: https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.15
- Download: https://github.com/UniversalDependencies/UD_English-EWT/archive/refs/tags/r2.15.zip

All three local dataset files were verified against the
official r2.15 release, allowing for line-ending differences.


The dataset contains English text from five genres:

- Weblogs
- Emails
- Newsgroups
- Yahoo Answers
- Reviews

Although the original dataset was developed for dependency
annotation and syntactic analysis, this project uses its
token sequences for next-word prediction.

### Original Dataset Statistics

| Split | Sentences | Tokens |
|---|---:|---:|
| Training | 12,544 | 204,579 |
| Validation | 2,001 | 25,149 |
| Test | 2,077 | 25,094 |
| Total | 16,622 | 254,822 |

The official training, validation, and test splits were preserved.

## 4. Data Preprocessing

The preprocessing pipeline includes:

1. Parsing CoNLL-U files using the conllu library.
2. Extracting surface-form tokens.
3. Inspecting empty sentences and duplicate sequences.
4. Checking sentence IDs and inferred document IDs.
5. Removing repeated sequences of at least 10 tokens
   within the same inferred document.
6. Removing one manually identified cross-split quotation
   occurrence from the test split.
7. Applying Unicode NFC normalization and lowercasing.
8. Replacing numeric tokens with `<NUM>`.
9. Replacing URL tokens with `<URL>`.
10. Preserving punctuation and token order.

Common short expressions and legitimate repeated language
patterns were retained.

Stopword removal, stemming, and lemmatization were not applied
because grammatical and sequential information is important
for next-word prediction.

### Preprocessed Dataset Statistics

| Split | Sentences | Tokens | Prediction events |
|---|---:|---:|---:|
| Training | 12,359 | 200,852 | 213,211 |
| Validation | 1,998 | 25,111 | 27,109 |
| Test | 2,065 | 24,892 | 26,957 |
| Total | 16,422 | 250,855 | 267,277 |

A total of 200 sentence occurrences were removed.

No overlapping inferred document IDs were detected between
the dataset splits. This does not guarantee the absence of
every possible form of content overlap.

## 5. Vocabulary Construction

The vocabulary was constructed exclusively from the training
dataset to prevent vocabulary-related data leakage.

Minimum frequency thresholds of 1, 2, 3, 5, and 10 were examined.

A minimum frequency of 2 was selected as a practical trade-off
between vocabulary size and unknown-token coverage.

### Vocabulary Configuration

| Item | Value |
|---|---:|
| Unique training tokens before filtering | 15,978 |
| Minimum frequency | 2 |
| Final vocabulary size | 8,556 |
| Prediction vocabulary size | 8,554 |
| Training UNK ratio | 3.70% |
| Validation UNK ratio | 8.78% |
| Test UNK ratio | 9.04% |

### Special Tokens

| Token | ID | Purpose |
|---|---:|---|
| `<PAD>` | 0 | Padding |
| `<UNK>` | 1 | Unknown token |
| `<BOS>` | 2 | Beginning of sentence |
| `<EOS>` | 3 | End of sentence |
| `<NUM>` | 4 | Numeric token |
| `<URL>` | 5 | URL token |

PAD and BOS are excluded from prediction targets.

### Token Encoding Examples

The following examples illustrate the vocabulary encoding
process using the constructed token-to-ID mapping.

| Sentence | Encoded tokens | Token IDs |
|---|---|---|
| i love | BOS, i, love, EOS | 2, 13, 223, 3 |
| i want to become | BOS, i, want, to, become, EOS | 2, 13, 113, 9, 468, 3 |
| i love xyzunseenword | BOS, i, love, UNK, EOS | 2, 13, 223, 1, 3 |

### Vocabulary Files

- `data/preprocessed/vocab_public.json`
- `data/preprocessed/neural_data_config.json`

The submitted vocabulary contains 8,556 tokens with
all original token IDs preserved.

For privacy purposes, 15 email-like tokens were replaced
with unique redaction placeholders.

The public vocabulary is provided for documentation
and inspection only.

The original operational vocabulary can be regenerated
after dataset preprocessing using:

```cmd
python src/build_vocabulary.py
```

No changes were made to the original vocabulary,
trained models, or experimental results.


## 6. Implemented Models

| Model | Description |
|---|---|
| A | Unigram language model |
| A1 | Bigram language model |
| A2 | Trigram language model |
| A3 | Interpolated N-gram language model |
| B | Feedforward neural language model with random embeddings |
| C | Feedforward neural language model with Word2Vec initialization |

Statistical reranking is implemented as an additional
ablation experiment on Model C, not as a separately
trained language model.

### 6.1 Statistical Language Models

Unigram:

    P(w) = C(w) / N

Bigram with add-k smoothing:

    P(w | h) = (C(h,w) + k) / (C(h) + kV)

Trigram with add-k smoothing:

    P(w | h1,h2) =
        (C(h1,h2,w) + k) / (C(h1,h2) + kV)

The selected smoothing coefficients were determined using
validation perplexity.

| Model | Selected smoothing coefficient |
|---|---:|
| Unigram | 0 |
| Bigram | 0.01 |
| Trigram | 0.001 |

### 6.2 Interpolated N-gram Model

The interpolated model combines unigram, bigram, and
trigram probability distributions.

    P_interpolation =
        0.3 * P_unigram
        + 0.6 * P_bigram
        + 0.1 * P_trigram

The weights were selected through validation grid search
using a step size of 0.1.

### 6.3 Neural Language Model

Models B and C use the same feedforward neural architecture.

    Two-token input context
              |
       Embedding layer
       2 x 64 dimensions
              |
        Concatenation
        128 dimensions
              |
        Hidden layer
        128 dimensions
              |
            Tanh
              |
        Output layer
        8,554 logits
              |
           Softmax
              |
     Next-token probabilities

Both neural models contain 1,667,562 trainable parameters.

### Neural Training Configuration

| Parameter | Value |
|---|---|
| Context size | 2 |
| Embedding dimension | 64 |
| Hidden dimension | 128 |
| Activation | Tanh |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 256 |
| Maximum epochs | 30 |
| Early stopping patience | 5 |
| Loss function | Cross-entropy |
| Random seed | 42 |
| Best epoch | 4 |
| Training device | CPU |

### 6.4 Word2Vec Initialization

Model C differs from Model B in the initialization
of its embedding layer.

Word2Vec was trained exclusively on the encoded
training corpus.

| Parameter | Value |
|---|---|
| Algorithm | Skip-gram |
| Embedding dimension | 64 |
| Context window | 5 |
| Minimum count | 1 |
| Negative samples | 5 |
| Epochs | 20 |
| Workers | 1 |
| Random seed | 42 |
| Covered vocabulary tokens | 8,553 |

The pretrained embedding vectors were rescaled to match
the mean row norm of the randomly initialized embeddings.

The embedding layer remained trainable during language
model training.

All other neural architecture and training settings
were held constant.

### 6.5 Statistical Reranking

Model C generates its Top-10 candidate tokens.

The candidates are reranked using:

    Score(w) =
        0.2 * P_neural(w)
        + 0.8 * P_interpolation(w)

The weights were selected using validation MRR.

The ranking outside the Top-10 candidate set is unchanged.

No additional model training is performed.

Reranking scores are not treated as a normalized
language-model probability distribution. Therefore,
reranked perplexity is not reported.

## 7. Evaluation Metrics

The following metrics are used:

- Cross-entropy
- Perplexity (PPL)
- Top-1 accuracy
- Top-5 accuracy
- Recall@10
- Mean Reciprocal Rank (MRR)

Perplexity is calculated as:

    PPL = exp(Cross-entropy)

All probabilistic models are evaluated using the same
encoded prediction targets.

Training data is used for model fitting, validation
data for configuration selection, and test data for
final evaluation.

The final configurations were frozen before test evaluation.

## 8. N-gram Sparsity Analysis

| Statistic | Bigram | Trigram |
|---|---:|---:|
| Theoretical combinations (V^n) | 73,170,916 | 625,904,015,464 |
| Observed training combinations | 86,621 | 157,533 |
| Singleton combinations | 62,912 | 139,065 |
| Unseen validation combinations | 27.08% | 62.85% |

The theoretical combination counts illustrate the growth
of the possible combination space using a vocabulary
size of 8,554.

Increasing N-gram order substantially increases the
possible combination space while the number of observed
training combinations remains limited.

Both unsmoothed bigram and trigram models produced
infinite validation perplexity because of zero-probability
prediction events.

Smoothing resolves zero probabilities but does not
eliminate the underlying data sparsity problem.

## 9. Validation Results

| Model | PPL | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| A - Unigram | 396.16 | 7.37% | 26.27% | 0.1560 |
| A1 - Bigram | 307.37 | 18.62% | 38.34% | 0.2797 |
| A2 - Trigram | 1349.35 | 17.60% | 32.30% | 0.2584 |
| A3 - Interpolation | 195.91 | 19.52% | 39.23% | 0.2881 |
| B - Random | 166.50 | 18.53% | 37.39% | 0.2774 |
| C - Word2Vec | 142.98 | 20.07% | 39.32% | 0.2939 |
| C + Reranking | N/A | 20.38% | 41.08% | 0.3010 |

## 10. Final Test Results

| Model | PPL | Top-1 | Top-5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| A - Unigram | 386.74 | 7.66% | 26.80% | 35.98% | 0.1594 |
| A1 - Bigram | 294.94 | 18.86% | 38.92% | 47.63% | 0.2830 |
| A2 - Trigram | 1289.21 | 17.72% | 33.21% | 44.55% | 0.2622 |
| A3 - Interpolation | 190.22 | 19.67% | 39.96% | 48.81% | 0.2916 |
| B - Random | 160.46 | 19.19% | 37.82% | 47.66% | 0.2833 |
| C - Word2Vec | **137.07** | 20.20% | 39.83% | **49.81%** | 0.2974 |
| C + Reranking | N/A | **20.61%** | **41.99%** | **49.81%** | **0.3049** |

Model C achieved the lowest test perplexity.

Statistical reranking achieved the highest Top-1 accuracy,
Top-5 accuracy, and MRR.

The complete evaluation results and performance graphs
are available in the `results/` directory.

[Final Test Results](results/16_final_test_results.csv)

## 11. Generalization Analysis

Test prediction events were divided into three categories
according to their occurrence in the training corpus.

| Category | Events | Ratio |
|---|---:|---:|
| Seen trigram | 10,256 | 38.05% |
| Seen context, unseen trigram | 9,693 | 35.96% |
| Unseen context | 7,008 | 26.00% |

### Test Perplexity by Category

| Model | Seen trigram | Seen context, unseen trigram | Unseen context |
|---|---:|---:|---:|
| Unigram | 147.74 | 1225.95 | 320.64 |
| Bigram | 32.60 | 1915.00 | 556.94 |
| Trigram | **20.06** | 26866.29 | 8554.00 |
| Interpolation | 33.07 | 996.26 | 249.23 |
| Model B | 28.14 | 891.45 | 191.30 |
| Model C | 24.90 | **764.90** | **154.22** |

The trigram model performs particularly well when the
complete target combination was observed during training.

However, Model C achieves the lowest perplexity in both
unseen-combination categories.

The results illustrate the generalization benefits of
neural language modeling and distributed representations
within the evaluated dataset.

[Generalization Results](results/16_test_generalization.csv)

## 12. Ablation Study

### Word2Vec Initialization

| Metric | Model B | Model C |
|---|---:|---:|
| Test perplexity | 160.46 | 137.07 |
| Top-1 accuracy | 19.19% | 20.20% |
| Top-5 accuracy | 37.82% | 39.83% |
| MRR | 0.2833 | 0.2974 |

Word2Vec initialization reduced test perplexity by
approximately 14.58% compared with random initialization.

### Statistical Reranking

| Metric | Model C | C + Reranking |
|---|---:|---:|
| Top-1 accuracy | 20.20% | 20.61% |
| Top-5 accuracy | 39.83% | 41.99% |
| Recall@10 | 49.81% | 49.81% |
| MRR | 0.2974 | 0.3049 |

Reranking corrected 696 previously incorrect Top-1
predictions and degraded 587 previously correct predictions.

The net improvement was 109 additional correct predictions.

Recall@10 remained unchanged because reranking only
reorders the existing Top-10 candidate set.

[Ablation Results](results/16_test_ablation.csv)

## 13. Error Analysis

Model C produced approximately 79.80% incorrect
Top-1 predictions across 26,957 test events.

The error analysis examines:

- Low-frequency target words.
- Previously unseen word combinations.
- Restricted two-token context.
- Information loss from unknown-token replacement.
- Capitalization information loss.
- Multiple plausible linguistic continuations.
- Successful and unsuccessful reranking cases.

Ten illustrative prediction cases were selected for
qualitative interpretation.

These examples were deliberately selected and are not
a statistically representative random sample.

[Detailed Error Analysis](results/error_analysis_public.md)

## 14. Self-Created Prediction Demonstrations

Five user-created inputs were evaluated independently
of the official test dataset.

| Input | Expected target | Model C Top-1 |
|---|---|---|
| I want to become rich | N/A | Comma |
| Vanishing gradient occurs in a deep neural network | N/A | Period |
| She has a sophisticated fashion taste | N/A | Period |
| I want to become | rich | a |
| I want to travel to Thailand next | year | day |

In the fourth example, Word2Vec initialization improved
the expected target rank from 2341 to 416.

In the fifth example, Model B correctly predicted
"year", while reranking improved its position in
Model C from third to second.

The examples demonstrate both the capabilities and
limitations of the implemented models.

No model retraining or hyperparameter optimization
was performed during the demonstrations.

[Custom Prediction Results](results/18_custom_prediction_summary.csv)

## 15. Project Structure

    NLP_Next_Word_Prediction/
    |
    |-- data/
    |   |-- raw/
    |   |-- preprocessed/
    |       |-- vocab_public.json
    |       |-- neural_data_config.json 
            |-- export_public_vocabulary.py
    |
    |-- models/
    |
    |-- results/
    |
    |-- src/
    |   |-- inspect_data.py
    |   |-- inspect_data_quality.py
    |   |-- analyze_duplicates.py
    |   |-- preprocess_data.py
    |   |-- analyze_vocabulary.py
    |   |-- build_vocabulary.py
    |   |-- train_unigram.py
    |   |-- train_bigram.py
    |   |-- train_trigram.py
    |   |-- train_interpolated.py
    |   |-- prepare_neural_data.py
    |   |-- train_neural.py
    |   |-- train_word2vec.py
    |   |-- analyze_generalization.py
    |   |-- evaluate_reranking.py
    |   |-- evaluate_test.py
    |   |-- analyze_errors.py
    |   |-- predict_next_word.py
    |
    |-- .gitignore
    |-- requirements.txt
    |-- README.md
    |-- changes.md

Raw datasets, generated datasets, trained model files,
virtual environments, and detailed event-level logs
are excluded from version control.

The excluded model files can be regenerated using
the provided training scripts.

## 16. Installation

### Environment

- Python 3.12.2
- PyTorch 2.2.2+cpu
- NumPy
- Pandas
- Matplotlib
- Conllu
- Gensim
- SciPy

The required package versions are specified in
`requirements.txt`.

Dependency resolution was successfully checked using
pip dry-run on Windows.

### Create a Virtual Environment

Windows Command Prompt:

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Dataset Preparation

Download the dataset from:

https://github.com/UniversalDependencies/UD_English-EWT/archive/refs/tags/r2.15.zip

The dataset release should match the original dataset
statistics reported in Section 3.

Create the required directories if they do not exist.

Place the following three files inside `data/raw/`:

    en_ewt-ud-train.conllu
    en_ewt-ud-dev.conllu
    en_ewt-ud-test.conllu

## 17. Execution Instructions

Run the following commands from the project root.

These commands regenerate the experimental artifacts.
Use a separate project copy to preserve the original results.

### Step 1: Data Inspection and Preprocessing

```cmd
python src/inspect_data.py
python src/inspect_data_quality.py
python src/analyze_duplicates.py
python src/preprocess_data.py
```

### Step 2: Vocabulary Construction

```cmd
python src/analyze_vocabulary.py
python src/build_vocabulary.py
```

### Step 3: Statistical Language Models

```cmd
python src/train_unigram.py
python src/train_bigram.py
python src/train_trigram.py
python src/train_interpolated.py
```

### Step 4: Neural Data Preparation

```cmd
python src/prepare_neural_data.py
```

### Step 5: Train Model B

```cmd
python src/train_neural.py --initialization random
```

### Step 6: Train Word2Vec Embeddings

```cmd
python src/train_word2vec.py
```

### Step 7: Train Model C

```cmd
python src/train_neural.py --initialization word2vec
```

### Step 8: Generalization Analysis

```cmd
python src/analyze_generalization.py
```

### Step 9: Statistical Reranking

```cmd
python src/evaluate_reranking.py
```

### Step 10: Final Test Evaluation

```cmd
python src/evaluate_test.py
```

### Step 11: Error Analysis

```cmd
python src/analyze_errors.py
```

The automatic script generates selected error examples
and quantitative summaries.

The public error analysis file additionally contains
manual qualitative interpretations.

### Step 12: Interactive Next-Word Prediction

```cmd
python src/predict_next_word.py
```

Example interaction:

    Enter your sentence: I want to become
    Expected next word: rich

The system displays:

- Normalized tokens.
- Vocabulary IDs.
- Unknown-token information.
- Actual model input context.
- Top-5 predictions from each model.
- Expected target probability and rank.
- Statistical reranking results.

Enter `/exit` to terminate the prediction session.

The interactive tokenizer approximates Universal
Dependencies tokenization.

## 18. Reproducibility

- Official dataset splits were preserved.
- Vocabulary construction uses training data only.
- Word2Vec training uses training data only.
- Validation data is used for model selection.
- Final test configurations were frozen before evaluation.
- Neural training uses random seed 42.
- Word2Vec uses seed 42 and one worker.
- Neural checkpoints correspond to the best validation epoch.
- Experimental configurations and results are saved.

The dataset release was verified against the official
UD English EWT r2.15 release.

Complete reproduction in a fresh environment has not
yet been verified.

Numerical results may vary across software versions,
hardware, and random initialization behavior.

## 19. Project Limitations and Future Improvements

### Limitations

- Limited training corpus size.
- Restricted two-token context.
- Poor prediction of rare words.
- Unknown-token replacement.
- Loss of capitalization information.
- Multiple valid next-word continuations.
- Restricted Top-10 reranking candidate set.
- Single-seed experimental evaluation.

### Future Improvements

- Larger training datasets.
- Subword tokenization.
- Longer input contexts.
- Recurrent and Transformer language models.
- Contextualized word representations.
- Multiple random seeds and statistical evaluation.

## 20. Conclusion

This project demonstrates the implementation and comparison
of statistical and neural next-word prediction models.

Increasing N-gram order exposes the limitations of
count-based language modeling under sparse observations.

Smoothing and interpolation improve statistical language
model performance, while neural language modeling further
reduces perplexity.

Word2Vec initialization improves the overall performance
of the feedforward neural language model.

Statistical reranking provides additional improvements
in ranking performance without retraining the neural model.

Nevertheless, rare-word prediction, vocabulary limitations,
and contextual ambiguity remain important challenges.

## 21. References

1. Silveira, N., et al. (2014).
   A Gold Standard Dependency Corpus for English.
   https://aclanthology.org/L14-1067/

2. Bengio, Y., Ducharme, R., Vincent, P.,
   and Jauvin, C. (2003).
   A Neural Probabilistic Language Model.
   https://www.jmlr.org/papers/v3/bengio03a.html

3. Mikolov, T., Chen, K., Corrado, G.,
   and Dean, J. (2013).
   Efficient Estimation of Word Representations in Vector Space.
   https://arxiv.org/abs/1301.3781

4. Universal Dependencies English Web Treebank.
   https://github.com/UniversalDependencies/UD_English-EWT

## 22. Implementation and AI Assistance

Implementation details, modifications, external resources,
and AI assistance are documented in [changes.md](changes.md).
