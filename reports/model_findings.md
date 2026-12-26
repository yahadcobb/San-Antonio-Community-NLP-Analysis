# Machine Learning Model Findings
## San Antonio Community NLP Analysis

### 1. Project Overview

This phase of the project focuses on using machine learning to
identify Technology-related discussions within Reddit comments
from the San Antonio community.

The analysis uses a cleaned dataset of 992 comments, divided into
793 training comments and 199 testing comments. Stratified sampling
was used to maintain similar proportions of Technology and
Non-Technology comments in both datasets.

To prepare the text for machine learning, Term Frequency-Inverse
Document Frequency (TF-IDF) was used to convert comments into
numerical features. These features include individual words and
two-word combinations.

Logistic Regression was selected as the initial classification
model to establish a baseline for evaluating performance.

The model was evaluated using precision, recall, F1-score, accuracy,
and a confusion matrix. An additional error analysis was conducted
to better understand where the model struggled.

The goal of this phase is to evaluate how effectively machine
learning can identify Technology-related comments and determine
which areas may benefit from further improvement.

### 2. Logistic Regression Results

The Logistic Regression model achieved an overall accuracy of
approximately 58% when evaluated on the 199 testing comments.

However, performance differed considerably between the two
classification categories.

| Classification | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Non-Technology | 0.68 | 0.74 | 0.71 |
| Technology | 0.31 | 0.25 | 0.28 |

The model performed better at identifying Non-Technology comments,
achieving an F1-score of 0.71 compared with 0.28 for Technology
comments.

Technology recall was particularly low at 0.25, meaning the model
correctly identified only about one-quarter of the actual
Technology-related comments.

These results show that the model struggles to recognize
Technology-related discussions consistently.

Although Logistic Regression provides a useful starting point,
its current performance is not strong enough to reliably identify
Technology-related comments.

**Key Finding:** The model achieved 58% accuracy, but its low
Technology recall and F1-score highlight significant limitations
in identifying the smaller classification category.

### 3. Model Error Analysis

To better understand the model's performance, the analysis examined
how often Logistic Regression incorrectly classified comments.

Of the 199 testing comments, 83 were classified incorrectly.

The confusion matrix produced the following results:

| Actual Classification | Predicted Non-Technology | Predicted Technology |
|---|---:|---:|
| Non-Technology | 100 | 36 |
| Technology | 47 | 16 |

The model correctly identified 100 Non-Technology comments and
16 Technology-related comments.

However, it incorrectly classified 36 Non-Technology comments as
Technology and 47 Technology comments as Non-Technology.

False negatives were the most common error, meaning the model
missed more Technology-related comments than it incorrectly
identified.

Of the 63 actual Technology comments in the testing dataset,
47 were incorrectly classified as Non-Technology. This means
the model failed to identify approximately 75% of the
Technology-related comments.

A review of sample errors also revealed several possible
classification challenges, including comments that mention
technology platforms without focusing on technology, short
comments with limited context, and potentially ambiguous labels.

These observations suggest areas for further investigation,
but additional analysis is needed to determine their impact
on model performance.

**Key Finding:** The model's largest weakness was failing to
recognize Technology-related comments, with 47 false negatives
compared with 36 false positives.

### 4. Conclusions and Recommendations

The Logistic Regression model provided an initial assessment of
how effectively machine learning can identify Technology-related
discussions within San Antonio Reddit comments.

Although the model achieved approximately 58% accuracy, its
performance varied considerably between the two classification
categories.

The model performed better on Non-Technology comments, while
Technology-related comments were frequently misclassified.

The error analysis revealed that false negatives were the most
common classification mistake, indicating that the model struggled
to recognize many Technology-related discussions.

These findings suggest several opportunities for improvement:

1. **Feature Engineering:** Explore additional text features that
   may capture the context of comments more effectively.

2. **Model Comparison:** Evaluate alternative classification
   algorithms to determine whether they improve performance.

3. **Hyperparameter Tuning:** Test different model settings using
   cross-validation on the training data.

4. **Annotation Review:** Examine ambiguous comments and
   classification guidelines to identify potential inconsistencies.

5. **Class Imbalance:** Investigate methods that may improve
   Technology classification without reducing overall reliability.

Future work should also extend the modeling process to the
Education and Workforce Development classification task.

**Overall Conclusion:** The initial model demonstrates the
challenges of classifying community discussions using text data.
While its current performance is limited, the results provide
a useful foundation for further experimentation and improvement.

### 5. Logistic Regression and LinearSVC Comparison

To explore whether a different classification algorithm could
improve performance, a Linear Support Vector Classifier (LinearSVC)
was developed using the same training and testing datasets as
Logistic Regression.

Both models used TF-IDF features, allowing their results to be
compared under consistent conditions.

The models produced the following results:

| Metric | Logistic Regression | LinearSVC |
|---|---:|---:|
| Accuracy | 0.58 | 0.60 |
| Macro F1-Score | 0.49 | 0.48 |
| Technology Precision | 0.31 | 0.29 |
| Technology Recall | 0.25 | 0.19 |
| Technology F1-Score | 0.28 | 0.23 |
| Non-Technology F1-Score | 0.71 | 0.73 |

LinearSVC achieved slightly higher overall accuracy, correctly
classifying approximately 60% of the testing comments compared
with 58% for Logistic Regression.

However, Logistic Regression performed better when identifying
Technology-related comments.

Its Technology recall was 0.25, compared with 0.19 for LinearSVC,
meaning both models missed a substantial portion of actual
Technology-related discussions.

These findings demonstrate why overall accuracy should not be
the only factor considered when comparing classification models.

Although LinearSVC achieved higher accuracy, Logistic Regression
provided better performance on the smaller Technology category.

Neither model demonstrated sufficiently strong performance to
reliably identify Technology-related comments.

**Key Finding:** Logistic Regression performed better on the
Technology classification, while LinearSVC achieved slightly
higher overall accuracy. Additional model development and
evaluation are needed before selecting a final approach.

### 6. Cross-Validation Model Comparison

To better understand how consistently the models performed,
five-fold stratified cross-validation was conducted using the
training dataset.

This approach allowed each model to be evaluated across five
different training and validation splits while maintaining
similar proportions of Technology and Non-Technology comments.

Both models used the same TF-IDF feature settings and
cross-validation strategy to support a consistent comparison.

The average validation results were:

| Metric | Logistic Regression | LinearSVC |
|---|---:|---:|
| Accuracy | 0.6154 | 0.6306 |
| Macro Precision | 0.5155 | 0.5184 |
| Macro Recall | 0.5084 | 0.5113 |
| Macro F1-Score | 0.4995 | 0.4961 |

LinearSVC achieved slightly higher average accuracy, precision,
and recall. However, Logistic Regression produced a slightly
higher Macro F1-score.

The difference in Macro F1-score was small, suggesting that
neither model demonstrated a clear overall advantage.

Both models produced Macro F1-scores near 0.50, indicating
that classification performance remains limited when both
categories are given equal importance.

These findings are consistent with the earlier test results,
which showed that both models struggled to identify
Technology-related comments.

**Key Finding:** Cross-validation confirmed that both models
have similar limitations. Further experimentation is needed
to determine whether changes to text features or model
settings can improve classification performance.

### 7. Logistic Regression Hyperparameter Tuning

To explore whether adjusting the model's settings could improve
classification performance, a grid search was conducted using
five-fold stratified cross-validation.

The search evaluated 10 combinations of regularization strength
(C) and class weighting, using Macro F1-score to compare results.

The best-performing configuration was:

- Regularization parameter (C): 1
- Class weighting: Balanced
- Best cross-validation Macro F1-score: 0.4995

Interestingly, these were the same settings used in the original
Logistic Regression baseline.

This means that none of the alternative configurations tested
produced a higher average Macro F1-score.

Although hyperparameter tuning did not improve performance,
the results provide useful information about the model's
limitations.

Simply adjusting regularization strength and class weighting
was not enough to address the difficulty of identifying
Technology-related comments.

Future experiments should investigate whether different text
features or feature combinations can improve classification.

**Key Finding:** Hyperparameter tuning did not improve the
Logistic Regression baseline. The best Macro F1-score remained
0.4995, suggesting that further improvements may require
changes beyond the model settings tested.

### 8. Character-Level TF-IDF Experiment

To explore whether a different approach to representing text could
improve classification, a Logistic Regression model was evaluated
using character-level TF-IDF features.

Unlike the original word-level approach, which used individual
words and two-word combinations, this experiment used sequences
of three to five characters.

Character-level features may help capture spelling variations,
abbreviations, and informal language commonly found in Reddit
comments.

Both approaches were evaluated using the same five-fold
cross-validation strategy and training dataset.

The results were:

| Metric | Word-Level TF-IDF | Character-Level TF-IDF |
|---|---:|---:|
| Accuracy | 0.6154 | 0.5927 |
| Macro Precision | 0.5155 | 0.5096 |
| Macro Recall | 0.5084 | 0.5076 |
| Macro F1-Score | 0.4995 | 0.5046 |

The character-level approach produced a slightly higher Macro
F1-score, increasing from 0.4995 to 0.5046.

However, overall accuracy decreased, and performance varied
more across the validation folds.

The improvement in Macro F1-score was relatively small,
suggesting that character-level features did not provide
a clear advantage over the original word-level approach.

These findings indicate that changing how text is represented
can influence model performance, but additional experimentation
is needed to determine which features are most useful.

**Key Finding:** Character-level TF-IDF slightly improved Macro
F1-score but reduced overall accuracy. The results do not
establish a meaningful performance advantage.

### 9. Combined Word-Level and Character-Level TF-IDF Experiment

To explore whether combining different text features could improve
classification performance, another Logistic Regression model was
evaluated using both word-level and character-level TF-IDF.

The word-level features captured individual words and two-word
combinations, while the character-level features captured sequences
of three to five characters.

Combining these approaches allowed the model to consider both
word patterns and smaller character sequences when classifying
Reddit comments.

The combined model was evaluated using the same five-fold
cross-validation strategy as the previous experiments.

The results were:

| Metric | Word-Level | Character-Level | Combined |
|---|---:|---:|---:|
| Accuracy | 0.6154 | 0.5927 | 0.6205 |
| Macro Precision | 0.5155 | 0.5096 | 0.5249 |
| Macro Recall | 0.5084 | 0.5076 | 0.5133 |
| Macro F1-Score | 0.4995 | 0.5046 | 0.5044 |

The combined approach achieved the highest average accuracy,
Macro Precision, and Macro Recall among the three feature
configurations.

However, its Macro F1-score was nearly identical to the
character-level model and only slightly higher than the
original word-level approach.

The combined model also showed greater variation in performance
across the validation folds.

Overall, the results suggest that combining word-level and
character-level features may provide some additional information,
but the improvement was not substantial.

**Key Finding:** Combining word-level and character-level TF-IDF
produced modest improvements in some metrics, but did not
meaningfully improve overall classification performance.

### 10. Comment Length and Classification Errors

To investigate whether comment length influenced classification
performance, the word counts of correctly and incorrectly
classified comments were compared.

Of the 199 testing comments, Logistic Regression correctly
classified 116 and incorrectly classified 83.

The analysis produced the following results:

| Metric | Incorrect Predictions | Correct Predictions |
|---|---:|---:|
| Comments | 83 | 116 |
| Average Word Count | 58.04 | 57.56 |
| Median Word Count | 34 | 38 |
| Standard Deviation | 63.61 | 83.78 |
| Maximum Word Count | 376 | 631 |

The average word counts were nearly identical between the two
groups, differing by less than one word.

Incorrectly classified comments had a slightly lower median
word count, but the difference was relatively small.

The results also showed that some longer comments were
classified correctly, indicating that longer text did not
necessarily lead to more prediction errors.

Overall, the descriptive findings do not suggest that comment
length alone explains the model's classification difficulties.

Other factors, such as ambiguous language, differences in
context, and annotation consistency, may be more relevant
to understanding prediction errors.

Further investigation would be needed to evaluate these
possibilities.

**Key Finding:** Correctly and incorrectly classified comments
had similar average word counts, suggesting that comment length
alone is unlikely to explain the model's limited performance.

### 11. Majority-Class Baseline Comparison

To better understand the performance of the machine learning models,
a simple majority-class baseline was evaluated using DummyClassifier.

This model always predicted Non-Technology, the most common
classification in the training dataset.

Unlike Logistic Regression and LinearSVC, the baseline did not
learn patterns from the Reddit comments.

The results were:

| Metric | DummyClassifier | Logistic Regression | LinearSVC |
|---|---:|---:|---:|
| Accuracy | 0.68 | 0.58 | 0.60 |
| Macro F1-Score | 0.41 | 0.49 | 0.48 |
| Technology Recall | 0.00 | 0.25 | 0.19 |
| Technology F1-Score | 0.00 | 0.28 | 0.23 |

Although DummyClassifier achieved the highest overall accuracy,
it failed to identify any Technology-related comments.

Its Technology precision, recall, and F1-score were all zero.

This demonstrates how overall accuracy can create a misleading
impression of model performance when classification categories
are imbalanced.

Logistic Regression and LinearSVC achieved lower accuracy but
successfully identified some Technology-related comments.

Their higher Macro F1-scores indicate better performance when
both classification categories are considered equally.

These findings reinforce the importance of selecting evaluation
metrics based on the research objective rather than relying
solely on overall accuracy.

**Key Finding:** The majority-class baseline achieved higher
accuracy but failed to identify Technology-related comments.
Macro F1-score and Technology recall provide more meaningful
measures of performance for this classification task.

### 12. Education and Workforce Development Classification Results

The machine learning analysis was extended to examine how effectively
Logistic Regression could identify Education and Workforce Development
(EWD) discussions within the San Antonio Reddit dataset.

The cleaned dataset contained 79 EWD-related comments and 913
Non-EWD comments, creating a substantial imbalance between
the two classification categories.

The data was divided into 793 training comments and 199 testing
comments using stratified sampling.

The Logistic Regression model used word-level TF-IDF features
and balanced class weights.

#### Test Set Performance

The model achieved approximately 89% accuracy on the testing
dataset. However, it failed to correctly identify any of the
16 EWD-related comments.

| Metric | EWD | Non-EWD |
|---|---:|---:|
| Precision | 0.00 | 0.92 |
| Recall | 0.00 | 0.97 |
| F1-Score | 0.00 | 0.94 |

The confusion matrix showed:

- 178 correctly classified Non-EWD comments.
- 5 Non-EWD comments incorrectly classified as EWD.
- 16 EWD comments incorrectly classified as Non-EWD.
- 0 correctly classified EWD comments.

These results demonstrate that high overall accuracy does not
necessarily indicate useful performance when one classification
category is substantially underrepresented.

#### Cross-Validation Results

Five-fold stratified cross-validation was also conducted using
the training dataset.

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.9117 | 0.0078 |
| Macro Precision | 0.4599 | 0.0015 |
| Macro Recall | 0.4952 | 0.0035 |
| Macro F1-Score | 0.4769 | 0.0021 |

The cross-validation results showed consistently high accuracy
but limited performance when both classification categories
were given equal importance.

The small variation between folds suggests that the model's
limitations were consistent across different validation splits.

Overall, the findings indicate that the current Logistic
Regression configuration is not effective at identifying
EWD-related discussions.

Further investigation should focus on improving minority-class
recognition through feature engineering, alternative modeling
approaches, and careful evaluation.

**Key Finding:** Despite achieving approximately 89% test accuracy,
the model failed to identify any EWD-related comments. This
highlights the importance of evaluating minority-class performance
rather than relying solely on overall accuracy.

### 13. EWD Majority-Class Baseline Comparison

To determine whether Logistic Regression provided an improvement
over a simple prediction strategy, a majority-class baseline
was evaluated for the EWD classification task.

The baseline used DummyClassifier to predict Non-EWD for every
comment, reflecting the most common category in the training data.

The results were:

| Metric | Logistic Regression | DummyClassifier |
|---|---:|---:|
| Accuracy | 0.89 | 0.92 |
| Macro F1-Score | 0.47 | 0.48 |
| EWD Precision | 0.00 | 0.00 |
| EWD Recall | 0.00 | 0.00 |
| EWD F1-Score | 0.00 | 0.00 |
| Non-EWD Recall | 0.97 | 1.00 |

The majority-class baseline achieved slightly higher accuracy
and Macro F1-score than Logistic Regression.

However, neither model correctly identified any EWD-related
comments in the testing dataset.

Both models produced an EWD recall and F1-score of zero.

This finding demonstrates that the current Logistic Regression
configuration does not provide a meaningful improvement over
the simple majority-class strategy for identifying EWD discussions.

Although overall accuracy remained high, the models failed
to recognize the category most relevant to the research question.

The results highlight the need to investigate alternative
features, modeling approaches, and strategies for handling
the substantial class imbalance.

**Key Finding:** Neither Logistic Regression nor the majority-class
baseline identified any EWD-related comments. The current
classification approach requires further improvement before
it can provide useful EWD predictions.

### 14. EWD Model Feature Interpretation

To better understand the EWD Logistic Regression model's
classification behavior, the coefficients associated with
its TF-IDF features were examined.

Logistic Regression assigns numerical coefficients to words
and phrases learned during training.

Because the model's class order was EWD followed by Non-EWD,
negative coefficients favored EWD predictions, while positive
coefficients favored Non-EWD predictions.

#### Features Associated with EWD

The strongest EWD-associated features included:

| Feature | Coefficient |
|---|---:|
| second | -1.6831 |
| ok | -1.4415 |
| google frustrating | -1.2195 |
| friend | -1.1935 |
| water | -1.1173 |
| facebook marketplace | -1.0475 |
| google | -0.9637 |

Many of these features represent general conversational
language or technology-related terms rather than concepts
directly associated with education or workforce development.

#### Features Associated with Non-EWD

The strongest Non-EWD-associated features included:

| Feature | Coefficient |
|---|---:|
| phone | 1.2056 |
| com | 0.9653 |
| www | 0.9551 |
| https | 0.8013 |
| use | 0.7671 |
| https www | 0.7231 |
| amp | 0.6938 |
| facebook com | 0.6680 |

Several features were associated with website addresses,
social media platforms, or general vocabulary.

#### Interpretation

The feature analysis raises questions about whether the
model learned patterns that meaningfully distinguish
EWD-related discussions from unrelated comments.

The presence of general vocabulary among the strongest
coefficients suggests that the model may be relying on
patterns that do not consistently represent the intended
classification topic.

However, coefficient magnitude alone does not establish
whether a feature is reliable or responsible for
classification errors.

Additional analysis would be needed to examine feature
frequency, class distributions, and prediction behavior.

These findings should also be considered alongside the
substantial class imbalance and potential annotation
inconsistencies identified during error analysis.

**Key Finding:** Many of the strongest EWD model coefficients
were associated with general language and technology-related
terms rather than clearly identifiable education or workforce
development concepts. This suggests that further investigation
of feature quality and annotation consistency is warranted.

### 15. EWD Feature Frequency Analysis

To investigate the patterns learned by the EWD Logistic
Regression model, ten selected TF-IDF features were examined
across the training dataset.

The analysis measured the percentage of comments containing
each feature within the EWD and Non-EWD categories.

Because the training dataset contained 63 EWD comments and
730 Non-EWD comments, percentages were used instead of raw
counts to account for differences in category size.

#### Feature Occurrence Comparison

| Feature | EWD (%) | Non-EWD (%) |
|---|---:|---:|
| second | 1.59 | 0.68 |
| friend | 4.76 | 0.96 |
| water | 4.76 | 1.51 |
| facebook marketplace | 3.17 | 0.96 |
| google | 38.10 | 30.27 |
| phone | 7.94 | 19.86 |
| www | 3.17 | 13.97 |
| https | 7.94 | 17.26 |
| use | 1.59 | 8.49 |
| help | 1.59 | 4.11 |

#### Interpretation

Several general conversational features appeared proportionally
more often in EWD-labeled comments.

For example, the word "friend" appeared in 4.76% of EWD
comments compared with 0.96% of Non-EWD comments.

Similarly, "water" and "facebook marketplace" appeared
proportionally more frequently in the EWD category.

These patterns help explain why the model assigned negative
coefficients to some features that do not directly represent
education or workforce development.

Other features, including "phone", "www", and "https",
appeared proportionally more often in Non-EWD comments.

This was consistent with their positive Logistic Regression
coefficients.

However, several features appeared in very few EWD comments,
making their observed associations potentially unstable.

The analysis was also limited to ten selected features and
does not represent the complete model vocabulary.

Overall, the findings suggest that the model may be learning
relationships influenced by the limited number of EWD
training examples and potentially inconsistent annotations.

Additional validation would be needed to determine whether
these patterns generalize to unseen comments.

**Key Finding:** Several strongly weighted EWD features were
more common within the EWD training category despite having
limited direct relevance to education or workforce development.
This highlights the importance of examining feature
distributions alongside model coefficients.

