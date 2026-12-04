
# Qualitative Error Analysis

## Methodology

Ten illustrative prediction cases were selected from the
final test evaluation to investigate different error
mechanisms in Model C and the effect of statistical
reranking.

The examples were deliberately selected rather than
randomly sampled. No additional training, inference,
or hyperparameter optimization was performed.

## Selected Examples

| No. | Category | Input context | True target | Model C prediction | Original rank | Reranked rank | Possible explanation |
|---|---|---|---|---|---:|---:|---|
| 1 | Rare target | and make | airline | sure | 8531 | 8531 | Rare target and preference for a common expression. |
| 2 | Rare target | doctor acted | arrogant | to | 8442 | 8442 | Low target frequency and unseen context. |
| 3 | Unseen context | i and | ii | do | 8543 | 8543 | Roman numeral ambiguity and loss of capitalization information. |
| 4 | Unseen context | the concept | discussed | of | 6276 | 6276 | Preference for a common grammatical continuation. |
| 5 | Unseen trigram | BOS BOS | alito | i | 8448 | 8448 | Absence of preceding lexical and topic information. |
| 6 | Unseen trigram | UNK about | opportunities | the | 8439 | 8439 | Information loss from unknown-token replacement and low target frequency. |
| 7 | Linguistic ambiguity | that does | n't | not | 2 | 1 | Both continuations are linguistically valid, but exact-token evaluation distinguishes them. |
| 8 | Semantic ambiguity | for san | francisco | diego | 2 | 1 | Multiple plausible geographical names. |
| 9 | Reranking success | setting feels | like | up | 10 | 1 | Statistical fusion promoted a correct neural candidate. |
| 10 | Reranking failure | this UNK | is | is | 1 | 6 | Statistical fusion incorrectly promoted punctuation. |

## Quantitative Error Analysis

Model C produced 5,446 correct Top-1 predictions and
21,511 incorrect predictions across 26,957 test events.

Overall Top-1 error rate: 79.80%.

### Error Rate by Generalization Category

| Category | Events | Error rate |
|---|---:|---:|
| Seen trigram | 10256 | 63.96% |
| Seen context, unseen trigram | 9693 | 95.14% |
| Unseen context | 7008 | 81.75% |

### Error Rate by Target Frequency

| Training frequency | Events | Error rate |
|---|---:|---:|
| Rare (2-5) | 1357 | 99.78% |
| Low (6-20) | 2531 | 99.01% |
| Medium (21-100) | 3701 | 97.41% |
| Frequent (101+) | 14697 | 79.92% |
| UNK | 2251 | 70.64% |
| Other special tokens | 2420 | 29.34% |

## Effect of Statistical Reranking

- Corrected Top-1 predictions: 696
- Degraded Top-1 predictions: 587
- Net additional correct predictions: 109
- Improved target ranks: 3493
- Worsened target ranks: 2546
- Unchanged target ranks: 20918

## Discussion

The results reveal a strong association between target
frequency, context familiarity, and prediction accuracy.

Although neural language modeling and Word2Vec
initialization mitigate certain limitations of conventional
N-gram models, rare-word prediction, restricted context
length, unknown-token replacement, and linguistic
ambiguity remain important challenges.

Statistical reranking improves aggregate ranking
performance but does not guarantee improvement for
every individual prediction.

The proposed explanations are qualitative interpretations,
not experimentally established causal relationships.

## Limitations

- Restricted two-token context.
- Limited training corpus size.
- Information loss caused by vocabulary reduction.
- Loss of capitalization information.
- Exact-token evaluation penalizes plausible alternatives.
- Reranking cannot recover targets outside its Top-10
  candidate set.
- Selected examples are illustrative rather than
  statistically representative.
- Experiments were conducted using a single random seed.
