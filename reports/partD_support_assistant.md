# Part D — Support assistant

## 1. Prompt-engineered ticket triage

Backend: Qwen/Qwen2.5-0.5B-Instruct (CPU, greedy decoding, do_sample=False).

Evaluation: tickets.sample(100, random_state=42), identical ordered rows for both prompts. Identical ticket text is excluded from the few-shot example pool, even if ticket IDs differ.

Distinct evaluation texts: 78. Six worked examples, one per category; text-disjointness assertion passed.

| Category | Example text |
| --- | --- |
| delivery_delay | food arrived after an hour this is the third time |
| refund | how do I get a refund for cancelled order very disappointed |
| wrong_item | received a different dish |
| payment_failure | money was deducted but order failed this is the third time |
| food_quality | biryani tasted bad and smelled off please help |
| account | want to delete my account please help |

### Zero Shot

Accuracy: 0.760000; invalid-output rate: 0.000000 (0/100).

| Category | Precision | Recall | Support | Invalid outputs |
| --- | --- | --- | --- | --- |
| delivery_delay | 0.818182 | 1.000000 | 18 | 0 |
| refund | 1.000000 | 0.769231 | 13 | 0 |
| wrong_item | 0.576923 | 0.833333 | 18 | 0 |
| payment_failure | 0.750000 | 0.913043 | 23 | 0 |
| food_quality | 1.000000 | 0.266667 | 15 | 0 |
| account | 0.800000 | 0.615385 | 13 | 0 |

Confusion matrix: rows = true class, columns = predicted valid class. Invalid predictions are omitted from this 6x6 matrix but counted as errors in accuracy and recall above.

| Actual / predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 1 | 10 | 0 | 2 | 0 | 0 |
| wrong_item | 3 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 21 | 0 | 2 |
| food_quality | 0 | 0 | 11 | 0 | 4 | 0 |
| account | 0 | 0 | 0 | 5 | 0 | 8 |

### Few Shot

Accuracy: 0.970000; invalid-output rate: 0.000000 (0/100).

| Category | Precision | Recall | Support | Invalid outputs |
| --- | --- | --- | --- | --- |
| delivery_delay | 1.000000 | 0.944444 | 18 | 0 |
| refund | 1.000000 | 1.000000 | 13 | 0 |
| wrong_item | 0.947368 | 1.000000 | 18 | 0 |
| payment_failure | 0.958333 | 1.000000 | 23 | 0 |
| food_quality | 1.000000 | 0.933333 | 15 | 0 |
| account | 0.923077 | 0.923077 | 13 | 0 |

Confusion matrix: rows = true class, columns = predicted valid class. Invalid predictions are omitted from this 6x6 matrix but counted as errors in accuracy and recall above.

| Actual / predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 17 | 0 | 0 | 0 | 0 | 1 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 1 | 0 | 14 | 0 |
| account | 0 | 0 | 0 | 1 | 0 | 12 |

### Comparison

Few-shot changed 23 of 100 predictions; accuracy changed by +21.00 percentage points and invalid outputs by +0. The examples provide labelled routing demonstrations; the observed change is specific to this synthetic sample and this small local model.
