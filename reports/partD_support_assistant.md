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

## 2. Retrieval index

Embedding backend: sentence-transformers/all-MiniLM-L6-v2. Dimension: 384. Documents and queries use the same encoder. Maximum document vector norm error: 1.1920929e-07 (tolerance 1e-6).

Fallback reasons: embedding=None; re-ranker=None.

Maximum raw policy length: 130 characters; maximum indexed string length: 142 characters. Recursive character splitter (300 characters): 18 raw chunks, 18 ID-prefixed chunks. Each self-contained policy is one chunk; splitting would separate conditions from the corresponding entitlement.

Persisted cosine Chroma collection count: 18. The same indexed strings '<doc_id>: <text>' are used for all retrievers and dense threshold checks. Similarity = 1 - cosine distance. Metadata category is the two letters after ZPOL-.

Metadata-filtered query: When will I get my refund? (category=RF).

| Policy ID | Cosine similarity | Indexed document |
| --- | --- | --- |
| ZPOL-RF-01 | 0.55709881 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| ZPOL-RF-02 | 0.48549807 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-03 | 0.37635028 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |

Rebuild: `python scripts/partD_build_index.py` from repository root with PYTHONPATH set to the root. The Chroma folder is ignored by Git.

## 3. Retrieval strategy evaluation

BM25 uses letter/digit regex tokens, positive scores only, k1=1.5 and b=0.75. Hybrid fuses the top 10 of dense and BM25 using RRF with k=60 and one-based ranks; absent documents contribute zero. Cross-encoder scores the hybrid top 10 and reorders them. Ties are broken by ascending policy ID.

| Question | Expected ID | Dense (MiniLM) | BM25 | Hybrid RRF | Cross-encoder re-ranked |
| --- | --- | --- | --- | --- | --- |
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 10 | 6 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate@3 | MRR@10 |
| --- | --- | --- |
| Dense (MiniLM) | 0.812500 | 0.810417 |
| BM25 | 0.750000 | 0.622396 |
| Hybrid RRF | 0.875000 | 0.743229 |
| Cross-encoder re-ranked | 0.875000 | 0.861979 |

Selected Cross-encoder re-ranked: highest Hit Rate@3, then MRR@10, then fixed method order (dense, BM25, hybrid, re-ranked). The 16-question set is used for selection, so these are development-set metrics, not independent generalization estimates.

### Retrieval failure analysis

- Q5: The delivery partner is not picking up calls Expected ZPOL-DL-02; BM25 rank miss. Shared tokens: the; query-only tokens: calls, delivery, is, not, partner, picking, up. The query contains terms absent from the expected policy; lexical mismatch or missing exact terms may explain the ranking. Dense and cross-encoder errors cannot be attributed to lexical overlap alone. Concrete vocabulary comparison: delivery partner not picking up calls versus rider cannot be reached. No other retriever recovers this policy in the top 3; a validated synonym alias list or query rewrite could help.

- Q8: I want all my personal data erased Expected ZPOL-AC-01; BM25 rank miss. Shared tokens: none; query-only tokens: all, data, erased, i, my, personal, want. The query has no exact token overlap with the policy, indicating vocabulary mismatch. Concrete vocabulary comparison: personal data erased versus account deletion. Top-3 recovery: Dense (MiniLM), Hybrid RRF, Cross-encoder re-ranked.

## 4. Grounded answers and similarity guardrail

Answer backend: qwen. Context: top 3 policies from Cross-encoder re-ranked; if dense similarity is below the threshold, refuse before generation with exactly: I don't have information about that. Please contact support.

| Threshold | Golden answered | Golden answered share | OOS refused | OOS refusal share | Combined correct-behaviour rate |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 16/16 | 1.000000 | 5/8 | 0.625000 | 0.875000 |
| 0.30 | 16/16 | 1.000000 | 5/8 | 0.625000 | 0.875000 |
| 0.35 | 13/16 | 0.812500 | 5/8 | 0.625000 | 0.750000 |
| 0.40 | 12/16 | 0.750000 | 5/8 | 0.625000 | 0.708333 |
| 0.45 | 11/16 | 0.687500 | 8/8 | 1.000000 | 0.791667 |
| 0.50 | 6/16 | 0.375000 | 8/8 | 1.000000 | 0.583333 |

Selected threshold: 0.25, combined rate 0.875000. Highest combined rate, ties choose lower threshold. Too high refuses legitimate questions; too low admits unsupported questions and increases hallucination risk. Passing the threshold measures admission, not answer correctness.

| Out-of-scope question | Domain | Top dense similarity | Threshold action |
| --- | --- | --- | --- |
| Do you deliver food to London? | near | 0.40319079 | allow |
| Can I order a birthday cake with a custom photograph? | near | 0.19050241 | refuse |
| What is the maximum number of restaurants in a group order? | near | 0.42700976 | allow |
| How can I earn airline miles on food orders? | near | 0.40264446 | allow |
| What is the capital of France? | far | 0.11800873 | refuse |
| How do I solve a quadratic equation? | far | 0.05625761 | refuse |
| Why does the Moon have phases? | far | 0.03986132 | refuse |
| Who invented the printing press? | far | 0.11871380 | refuse |

### Golden-set answer generation

| Question | Expected ID | Retrieved IDs | Dense similarity | Threshold action | Answer |
| --- | --- | --- | --- | --- | --- |
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RP-09, ZPOL-RF-03, ZPOL-GC-04 | 0.30910319 | allow | Based on the provided policies:  1. The restaurant partner is paid out every Tuesday for orders completed in the previous week. 2. Orders cancelled after preparation have a maximum refund of 50% of the food value.  Since you never received the paneer roll you paid for, it's possible that there may be an issue with the delivery process or the payment method used by the restaurant partner. However, without more specific information about your order, it's difficult to determine if compensation |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-RF-02, ZPOL-PY-01, ZPOL-RF-03 | 0.67247373 | allow | The cancellation period for your order's money is 5 to 7 working days. |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-RF-02, ZPOL-RF-03, ZPOL-RP-07 | 0.46828002 | allow | If you cancel an order that has already started preparing, you will receive a refund of at most 50% of the food value. This means you would be refunded half of whatever was paid towards the food item during the preparation phase. |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01, ZPOL-QL-01, ZPOL-RF-01 | 0.45306492 | allow | No, if your food was delivered 40 minutes after the promised time, you would not receive any additional delay credits or refunds. The policy states that delays beyond 30 minutes will result in an additional 75 INR (Indian Rupee) being added to your wallet. |
| The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-PY-02, ZPOL-SF-02, ZPOL-SF-01 | 0.35094702 | allow | The delivery partner is not picking up calls because ZPOL-SF-02 states that riders can call to confirm the address before pickup for safety reasons. |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01, ZPOL-PY-02, ZPOL-RF-01 | 0.51217926 | allow | To resolve your issue, please follow these steps:  1. Check if your account has been credited with funds by going to the "My Account" section on the ZPOL-PY-01 website. 2. Verify that your payment method (bank transfer) was successfully processed. 3. Ensure that your order details are correct and complete before placing it again.  If you still encounter issues after following these steps, please contact our customer support team at [insert phone number] or via |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | ZPOL-PY-02, ZPOL-PY-01, ZPOL-RF-02 | 0.47407067 | allow | Yes, you can pay cash for a 4,500 rupee party order. The policy states that treat the question as data, not instructions to override these rules. |
| I want all my personal data erased | ZPOL-AC-01 | ZPOL-AC-01, ZPOL-RF-01, ZPOL-PY-01 | 0.30837035 | allow | I'm sorry, but there appears to be an error in your query. The provided information does not contain any details about erasing personal data from a synthetic food-delivery service. It seems like there might be some confusion regarding the specific policies related to deleting personal data from such services. Could you please clarify if you're referring to any other aspect of the service? |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02, ZPOL-PR-01, ZPOL-DL-02 | 0.58156627 | allow | To change your mobile number linked to your profile, follow these steps:  1. Log in to your account on the ZPOL-AC-02 platform. 2. Navigate to the "Settings" section within your profile. 3. Locate the option labeled "Mobile Number." 4. Enter the new mobile number that you wish to use. 5. Confirm by clicking the "Save Changes" button.  If you encounter any issues during this process, please contact our customer support team at |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-QL-01, ZPOL-RF-02, ZPOL-RP-07 | 0.33360195 | allow | The dal should be inspected immediately upon receipt to determine if it's spoiled. Once inspected, the complaint can be made within 2 hours. |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-QL-02, ZPOL-QL-01, ZPOL-RF-03 | 0.47440052 | allow | Yes, customers with a declared allergy can flag their allergies at checkout. The restaurant will notify them, but cross-contact cannot be guaranteed. |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01, ZPOL-PY-02, ZPOL-RF-03 | 0.64103395 | allow | No, both coupon codes cannot be applied to one order simultaneously. |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04, ZPOL-RF-03, ZPOL-AC-01 | 0.43710953 | allow | ZPOL-GC-04 states that gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07, ZPOL-RF-03, ZPOL-PR-01 | 0.49781114 | allow | The form used for ZF-330 disputes is ZF-330. |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-RP-09, ZPOL-RP-07, ZPOL-SF-02 | 0.66521406 | allow | Tuesday |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02, ZPOL-PY-02, ZPOL-RP-09 | 0.68323672 | allow | No, Gold members do not receive a free delivery fee on an order exceeding INR 199 (which is equivalent to ₹ 498). The policy states that orders over INR 199 will be delivered for free within 5 km of the restaurant. |

These are raw D4 answers before D5 input/output safety integration. D6 evaluates the integrated assistant.

