# Exploratory Data Analysis Findings
## San Antonio Community NLP Analysis

### 1. Project Overview

This project examines Reddit comments from the San Antonio community
to better understand conversations surrounding Technology and
Education and Workforce Development (EWD).

The original dataset contained 1,000 comments. After reviewing the
data for quality issues, including duplicate records, inconsistent
classification labels, deleted comments, and automated moderation
messages, the final dataset contained 992 comments.

The exploratory analysis focuses on three main areas: how frequently
Technology and EWD topics appear in the dataset, whether comment
lengths differ across categories, and how often the two topics overlap.

The findings provide a better understanding of the dataset and help
identify potential challenges to consider when developing machine
learning models.


### 2. Technology Classification Distribution

Of the 992 comments analyzed, 316 (31.85%) were classified as
Technology-related, while 676 (68.15%) were classified as
Non-Technology.

This shows that approximately one-third of the comments focused
on Technology, while the majority discussed other topics.

Although both categories are represented in the dataset, there
are considerably fewer Technology-related comments. This difference
is important because it may affect how well a machine learning
model learns to recognize each category.

When evaluating the models, we will consider precision, recall,
and F1-score to better understand how accurately each category
is identified rather than relying only on overall accuracy.

**Key Finding:** Technology-related discussions accounted for
approximately 32% of the analyzed comments, making them the
smaller classification group.


### 3. Education and Workforce Development Classification Distribution

Education and Workforce Development (EWD) discussions were much
less common in the dataset. Only 79 comments (7.96%) were classified
as EWD-related, compared with 913 comments (92.04%) classified
as Non-EWD.

This difference creates a significant imbalance between the two
categories and presents a challenge for machine learning.

For example, a model that classified every comment as Non-EWD
would achieve approximately 92% accuracy. However, it would fail
to identify any comments that actually discuss Education and
Workforce Development.

This example demonstrates why accuracy alone can be misleading
when one category represents such a small portion of the data.

As we move into machine learning, precision, recall, and F1-score
will be especially important for evaluating how well the models
identify EWD-related comments.

**Key Finding:** Fewer than 8% of the comments were related to
Education and Workforce Development. This imbalance will require
careful attention when evaluating model performance.


### 4. Comment Length Analysis

The analysis also examined the length of Reddit comments to see
whether certain classification categories tended to contain
longer or shorter discussions.

Across the dataset, comments contained an average of approximately
61 words, while the median was 35 words. The difference between
these values suggests that most comments were relatively short,
but a smaller number of much longer comments increased the average.

The longest comment contained 1,429 words, demonstrating how much
comment lengths varied throughout the dataset.

When comparing the classification categories, the average word
counts were relatively similar:

- Non-Technology comments averaged 62.21 words.
- Technology comments averaged 58.65 words.
- EWD comments averaged 58.06 words.
- Non-EWD comments averaged 61.34 words.

Non-Technology comments were slightly longer on average than
Technology comments. A similar pattern appeared when comparing
Non-EWD and EWD comments.

However, these differences were small compared with the overall
variation in comment lengths.

Based on these descriptive results, comment length alone does not
appear to provide a strong distinction between the classification
categories. Additional modeling would be needed to determine
whether word count contributes useful predictive information.

**Key Finding:** Comment lengths varied considerably, but average
word counts were similar across classification groups. This
suggests that word count alone may have limited value for
distinguishing Technology and EWD-related discussions.

### 5. Technology and EWD Classification Overlap

The analysis also examined how often Technology and Education and
Workforce Development (EWD) classifications appeared together.

Of the 79 comments classified as EWD-related, 34 were also classified
as Technology-related. This represents approximately 43% of all
EWD comments.

Looking at the relationship from another perspective, 10.76% of
Technology-related comments were also classified as EWD, compared
with 6.66% of Non-Technology comments.

These results show that EWD-related discussions were proportionally
more common among Technology-related comments.

However, this overlap does not necessarily mean that the comments
specifically discussed technology education or workforce training.
A closer review of the actual comments would be needed to understand
the topics being discussed.

**Key Finding:** Technology and EWD classifications overlapped in
34 comments, suggesting that some community discussions addressed
topics associated with both categories.

### 6. Conclusions and Next Steps

The exploratory analysis provided a clearer understanding of the
San Antonio Reddit dataset and identified several factors that
will be important during machine learning development.

Technology-related comments represented approximately 32% of the
cleaned dataset, while Education and Workforce Development (EWD)
comments accounted for less than 8%.

These differences show that both classification tasks involve
uneven class distributions, particularly the EWD category.

The analysis also found considerable variation in comment lengths.
However, average word counts were relatively similar across
classification groups, suggesting that comment length alone may
not be particularly useful for distinguishing between categories.

Additionally, the overlap analysis identified 34 comments classified
as both Technology and EWD-related, showing that the two categories
are not mutually exclusive.

Moving forward, the project will focus on developing and comparing
machine learning models to determine how effectively Reddit comments
can be classified.

Model evaluation will consider:

- Precision, recall, and F1-score.
- Performance across majority and minority classes.
- Different approaches to extracting features from text.
- Common prediction errors and opportunities for improvement.

Overall, these findings provide a foundation for the next phase
of the project and highlight the importance of evaluating model
performance carefully, particularly when classification categories
are imbalanced.
