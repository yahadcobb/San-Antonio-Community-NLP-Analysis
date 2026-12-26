# San Antonio Community NLP Analysis

### Exploring Technology, Education, and Workforce Development Discussions Using Python

**Author:** Yahad Cobb  
**Program:** Master of Science in Data Analytics, University of Texas at San Antonio (UTSA)

## Project Overview

Online communities provide valuable insight into the topics, concerns, and experiences that matter to local residents. However, identifying specific subjects within large collections of comments can be challenging.

This project examines Reddit discussions from the San Antonio community to explore how natural language processing (NLP) and machine learning can identify conversations related to technology and Education and Workforce Development (EWD).

Originally developed as part of a graduate Data Foundations group project, this expanded analysis investigates the quality of the annotated dataset, explores classification patterns, compares machine learning approaches, and examines why certain comments are difficult to classify.

Rather than focusing exclusively on improving model accuracy, the analysis emphasizes understanding model behavior, evaluating limitations, and identifying opportunities for more reliable classification.

## Research Questions

The analysis addresses five questions:

1. How frequently do Technology and EWD discussions appear in the dataset?
2. How effectively can machine learning models distinguish Technology-related comments from unrelated discussions?
3. How well can the models identify EWD-related comments despite substantial class imbalance?
4. What types of classification errors occur, and could annotation inconsistencies contribute to those errors?
5. What do the models' learned features reveal about their classification behavior?

## Dataset

The original dataset contains 1,000 Reddit comments collected from the San Antonio community.

Each comment includes:

- **Body:** The text of the Reddit comment.
- **technology_label:** Technology or Non-Technology classification.
- **ewd_label:** EWD or Non-EWD classification.

The original annotations were developed during the group project.

### Data Cleaning

Before analysis, the dataset was examined for duplicate records, missing or unusable comments, and classification inconsistencies.

Cleaning included:

- Removing exact duplicate records.
- Investigating duplicate comments with conflicting classifications.
- Removing a deleted comment.
- Removing an automated moderation message.
- Preserving the original dataset separately from the cleaned version.

After cleaning, **992 comments** remained.

### Classification Distribution

| Classification Task | Category | Comments |
|---|---|---:|
| Technology | Technology | 316 |
| Technology | Non-Technology | 676 |
| EWD | EWD | 79 |
| EWD | Non-EWD | 913 |

Both classification tasks contained more negative than positive examples, with the imbalance particularly pronounced for EWD.

## Tools and Methods

The analysis was conducted using Python.

**Primary tools and libraries:**

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

### Analytical Workflow

The project followed five stages:

1. **Data quality assessment:** Examine missing values, duplicates, and annotation consistency.
2. **Exploratory data analysis:** Investigate category distributions, comment lengths, and classification overlap.
3. **Machine learning:** Train and evaluate text classification models.
4. **Error analysis:** Examine incorrectly classified comments and potential annotation issues.
5. **Model interpretation:** Investigate influential text features and their occurrence rates.

### Machine Learning Approach

Text was converted into numerical features using Term Frequency-Inverse Document Frequency (TF-IDF).

The analysis evaluated:

- Logistic Regression
- Linear Support Vector Classification (LinearSVC)
- Majority-class baseline classifiers

Additional Technology classification experiments included:

- Five-fold stratified cross-validation.
- Hyperparameter tuning.
- Word-level TF-IDF features.
- Character-level TF-IDF features.
- Combined word-level and character-level features.

Models were evaluated using accuracy, precision, recall, F1-score, confusion matrices, and cross-validation.

Macro F1-score received particular attention because it evaluates performance across both classification categories without allowing the majority category to dominate the average.

## Key Findings

### 1. Technology Classification

Technology classification proved challenging.

The Logistic Regression model achieved approximately 58% test accuracy, while LinearSVC achieved approximately 60%.

| Metric | Logistic Regression | LinearSVC | Majority Baseline |
|---|---:|---:|---:|
| Accuracy | 0.58 | 0.60 | 0.68 |
| Macro F1-Score | 0.49 | 0.48 | 0.41 |
| Technology Recall | 0.25 | 0.19 | 0.00 |
| Technology F1-Score | 0.28 | 0.23 | 0.00 |

Although the majority-class baseline achieved the highest accuracy, it failed to identify any Technology-related comments.

Logistic Regression achieved the highest Macro F1-score among these three test-set models.

This demonstrates why overall accuracy alone is insufficient for evaluating classification performance.

### 2. Additional Technology Model Experiments

Several feature configurations and modeling approaches were evaluated using cross-validation.

The strongest observed Macro F1-scores included:

| Approach | Cross-Validation Macro F1 |
|---|---:|
| Logistic Regression, word-level TF-IDF | 0.4995 |
| LinearSVC | 0.4961 |
| Character-level TF-IDF | 0.5046 |
| Combined word and character TF-IDF | 0.5044 |

Character-level features produced a modest improvement in cross-validation Macro F1-score.

However, none of the evaluated approaches demonstrated a substantial improvement in classification performance.

These findings suggest that changing feature representations alone may not resolve the underlying classification difficulties.

### 3. EWD Classification

EWD classification presented an even greater challenge.

Only 79 of the 992 cleaned comments were labeled EWD.

The Logistic Regression model achieved approximately 89% test accuracy but failed to correctly identify any of the 16 EWD comments in the test set.

| Metric | Logistic Regression | Majority Baseline |
|---|---:|---:|
| Accuracy | 0.89 | 0.92 |
| Macro F1-Score | 0.47 | 0.48 |
| EWD Precision | 0.00 | 0.00 |
| EWD Recall | 0.00 | 0.00 |
| EWD F1-Score | 0.00 | 0.00 |

The majority-class baseline achieved higher accuracy by predicting Non-EWD for every comment.

Neither model successfully identified EWD-related comments.

Five-fold cross-validation produced a mean Macro F1-score of approximately 0.477 for EWD Logistic Regression, reinforcing concerns about the model's limited ability to distinguish the minority category.

### 4. Classification Error Analysis

Error analysis was conducted to better understand model limitations.

For Technology classification, 47 false-negative predictions were identified for annotation review.

A preliminary review suggested that some comments might have been inconsistently labeled, while others required additional context.

For EWD classification, 21 incorrect predictions were examined:

- 16 false negatives.
- 5 false positives.

Several EWD-labeled comments appeared to focus on topics unrelated to education or workforce development.

However, these observations were treated as preliminary findings rather than confirmed annotation errors.

**No original classification labels were changed during the review.**

The findings suggest that annotation consistency and contextual ambiguity warrant further investigation.

### 5. EWD Feature Interpretation

The EWD Logistic Regression model's learned coefficients were examined to identify words and phrases associated with its predictions.

Several strongly weighted EWD-associated features included:

- `second`
- `friend`
- `water`
- `google`
- `facebook marketplace`

Many of these features were not directly associated with education or workforce development.

A frequency analysis showed that some general terms appeared proportionally more often in EWD-labeled training comments.

For example:

| Feature | EWD Comments | Non-EWD Comments |
|---|---:|---:|
| friend | 4.76% | 0.96% |
| water | 4.76% | 1.51% |
| google | 38.10% | 30.27% |
| phone | 7.94% | 19.86% |
| www | 3.17% | 13.97% |

These findings help explain some of the associations learned by the model.

However, several features appeared in very few EWD comments, limiting confidence in their reliability.

Feature coefficients and occurrence rates alone cannot establish whether particular words caused classification errors.

## Project Limitations

Several limitations should be considered when interpreting the findings.

**Class imbalance:** EWD comments represented a small proportion of the dataset, limiting the number of positive examples available for training and evaluation.

**Annotation consistency:** Preliminary reviews identified classifications that may require further examination. These were not treated as confirmed labeling errors.

**Contextual ambiguity:** Some Reddit comments were difficult to interpret without their surrounding discussions.

**Dataset size:** The relatively small dataset limits the evidence available for evaluating classification performance.

**Model generalization:** Results from this dataset do not establish how reliably the models would perform on other Reddit communities or future discussions.

**Feature reliability:** Some influential features appeared infrequently, making their learned associations potentially unstable.

## Recommendations for Future Work

Future analysis could investigate:

1. Reviewing annotation guidelines and resolving confirmed inconsistencies.
2. Expanding the number of labeled EWD comments.
3. Evaluating alternative text representations and classification approaches.
4. Investigating minority-class recognition using appropriate evaluation metrics.
5. Examining the influence of surrounding discussion context.
6. Reassessing model performance after improvements to data quality.

Any changes to annotations should be documented and evaluated separately from the original results to preserve reproducibility.

## Project Structure

```text
San Antonio Community NLP Analysis/
|
|-- data/
|   |-- gold_standard_dataset.csv
|   |-- cleaned_reddit_comments.csv
|
|-- scripts/
|   |-- 01_data_quality.py
|   |-- 02_exploratory_analysis.py
|   |-- 03_machine_learning.py
|
|-- reports/
|   |-- annotation_review_log.md
|   |-- eda_findings.md
|   |-- ewd_classification_errors.csv
|   |-- logistic_regression_errors.csv
|   |-- model_findings.md
|   |-- technology_annotation_review.csv
|
|-- visualizations/
|   |-- classification_overlap_heatmap.png
|   |-- comment_length_histogram.png
|   |-- ewd_distribution.png
|   |-- technology_distribution.png
|
|-- README.md
```

## Reproducibility

The Python scripts are organized in the order of the analytical workflow.

To reproduce the analysis:

1. Download or clone the repository.
2. Install the required Python packages.
3. Run `01_data_quality.py` to prepare the cleaned dataset.
4. Run `02_exploratory_analysis.py` to generate exploratory findings.
5. Run `03_machine_learning.py` to evaluate the classification models.

The scripts should be reviewed for local file-path requirements before execution in a different environment.

A `requirements.txt` file will be added to document the required Python packages.

## Conclusion

This project demonstrates how natural language processing and machine learning can be used to investigate community discussions while highlighting the importance of data quality and responsible model evaluation.

Although the models achieved varying levels of overall accuracy, their ability to identify Technology and EWD discussions remained limited.

The analysis showed that high accuracy does not necessarily indicate useful classification performance, particularly when the dataset contains substantially more examples of one category than another.

Error analysis and feature interpretation also raised important questions about annotation consistency, contextual ambiguity, and the reliability of learned language patterns.

Rather than treating model performance as a single score, this project emphasizes understanding what the results mean, identifying limitations, and using evidence to guide future improvements.

The work demonstrates practical experience in Python programming, exploratory data analysis, NLP, machine learning evaluation, and communicating analytical findings.

