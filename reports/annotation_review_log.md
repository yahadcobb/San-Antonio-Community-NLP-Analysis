# Technology Classification Annotation Review
## San Antonio Community NLP Analysis
### Preliminary Review of 47 False-Negative Comments

To better understand the Logistic Regression model's classification
errors, 47 comments originally labeled Technology but predicted
as Non-Technology were examined.

The comments were provisionally organized into three categories:

| Review Category | Comments |
|---|---:|
| Likely correctly labeled Technology | 13 |
| Potentially inconsistent Technology labels | 23 |
| Ambiguous - Additional context needed | 11 |
| **Total** | **47** |

Several comments clearly discussed technology products and services,
including internet connectivity, software, computer education,
and technology companies.

Other comments mentioned technology platforms such as Google,
Facebook, or Reddit, but appeared to focus primarily on unrelated
topics, including local businesses, travel, employment, and
community activities.

Some comments lacked sufficient context to determine whether
Technology was their primary subject.

These observations suggest that annotation inconsistencies may
contribute to the model's classification difficulties.

However, these categories represent preliminary review judgments,
not confirmed annotation errors.

The review was limited to false-negative predictions and does
not represent the entire dataset.

No original classification labels were changed.

**Key Finding:** Potential annotation inconsistencies and
context-dependent comments warrant further investigation before
making changes to the gold-standard labels.

### Preliminary Review of EWD Classification Errors

The EWD Logistic Regression model incorrectly classified 21
of the 199 testing comments.

These errors included:

- 16 false negatives: EWD comments predicted as Non-EWD.
- 5 false positives: Non-EWD comments predicted as EWD.

#### Annotation Review Findings

A preliminary review identified several comments whose original
classifications warrant further investigation.

Some comments clearly discussed education, employment, or
professional development, including:

- College classes and academic projects.
- Programming skills and professional experience.
- Employment opportunities associated with Toyota.

Other comments originally labeled EWD appeared to focus on
unrelated subjects, including:

- Traffic safety and distracted driving.
- Border safety.
- Gym recommendations.
- Social media activity.

These examples suggest that some EWD annotations may be
inconsistent with the intended classification criteria.

Several comments were also difficult to evaluate without
additional context.

For example, discussions involving small businesses,
economic conditions, or educational experiences may require
closer examination of the original annotation guidelines.

#### Interpretation

The findings suggest that annotation quality may contribute
to the model's difficulty identifying EWD-related discussions.

However, model errors do not automatically indicate incorrect
original labels.

The review examined only incorrectly classified comments,
so the findings cannot be generalized to the entire dataset.

No original classification labels were changed.

#### Recommended Next Steps

1. Revisit the original EWD classification criteria.
2. Investigate potentially inconsistent annotations.
3. Review ambiguous comments using additional context.
4. Preserve the original dataset for reproducibility.
5. Evaluate whether annotation improvements are justified
   before retraining classification models.

**Key Finding:** The EWD error analysis identified potential
annotation inconsistencies and context-dependent classifications
that warrant further investigation. These findings may help
explain the model's limited minority-class performance.

