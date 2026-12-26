# SECTION 1: IMPORT REQUIRED LIBRARIES

# Import pandas to load and manipulate the cleaned dataset.
import pandas as pd

# Import Path to construct file locations across different computers.
from pathlib import Path

# Import tools for splitting data and evaluating models.
# train_test_split separates training and testing data.
# StratifiedKFold creates cross-validation folds while preserving class proportions.
# cross_validate evaluates model performance across multiple training/validation splits.
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

# Import TfidfVectorizer to convert text into numerical features.
# Machine learning algorithms require numerical representations of text.
from sklearn.feature_extraction.text import TfidfVectorizer

# Import Pipeline to organize machine learning workflows.
# Import FeatureUnion to combine multiple feature extraction methods.
# FeatureUnion allows word-level and character-level TF-IDF features
# to be combined into a single numerical feature representation.
from sklearn.pipeline import Pipeline, FeatureUnion

# Import LogisticRegression to build a classification model.
from sklearn.linear_model import LogisticRegression

# Import LinearSVC to build a linear Support Vector Machine classifier.
# LinearSVC is useful for working with high-dimensional text features.
# We'll compare its performance with our Logistic Regression model.
from sklearn.svm import LinearSVC

# Import DummyClassifier to establish a simple baseline for comparison.
# A dummy classifier makes predictions using a basic strategy
# rather than learning patterns from the input features.
# This helps determine whether our machine learning models
# outperform a simple majority-class prediction strategy.
from sklearn.dummy import DummyClassifier

# Import classification_report to evaluate precision, recall, and F1-score.
# Import confusion_matrix to count correct and incorrect predictions by class.
from sklearn.metrics import classification_report, confusion_matrix

# SECTION 2: LOAD THE CLEANED DATASET

# Identify the main project folder by moving up two levels from this script.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Construct the path to the cleaned Reddit comments dataset.
# Using the cleaned file ensures our models use the prepared data.
DATA_PATH = PROJECT_DIR / "data" / "cleaned_reddit_comments.csv"

# Load the cleaned Reddit comments into a pandas DataFrame.
# This dataset contains the records prepared during data cleaning.
df = pd.read_csv(DATA_PATH)

# Display a heading to identify the machine learning analysis.
print("SAN ANTONIO COMMUNITY NLP ANALYSIS")
print("MACHINE LEARNING MODEL DEVELOPMENT")
print("=" * 45)

# Confirm the dataset dimensions before preparing the models.
# We expect 992 rows and 3 columns.
print("\nModeling dataset shape:")
print(df.shape)

# SECTION 3: DEFINE THE CLASSIFICATION TASK

# Select the Reddit comment text as the model's input data.
# X represents the information the model will use to make predictions.
X = df["Body"]

# Select the Technology classification as the target variable.
# y contains the correct labels the model will learn to predict.
y = df["technology_label"]

# SECTION 4: SPLIT DATA INTO TRAINING AND TESTING SETS

# Divide the dataset into training (80%) and testing (20%) subsets.
# test_size=0.20 reserves 20% of the data for final evaluation.
# random_state=42 makes the random split reproducible.
# stratify=y preserves approximately the same class proportions in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display the number of comments assigned to the training set.
print("\nTraining set size:")
print(len(X_train))

# Display the number of comments reserved for testing.
print("\nTesting set size:")
print(len(X_test))

# Display the distribution of Technology labels in the training set.
print("\nTraining label distribution:")
print(y_train.value_counts())

# Display the distribution of Technology labels in the testing set.
print("\nTesting label distribution:")
print(y_test.value_counts())

# SECTION 5: CONVERT TEXT INTO NUMERICAL FEATURES

# Create a TF-IDF vectorizer to transform text into numerical values.
# TF-IDF assigns weights based on how important words are within documents.
# stop_words="english" removes common English words such as "the" and "and".
# ngram_range=(1, 2) includes individual words and two-word combinations.
# max_features=20000 limits the number of features created.
tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=20000
)

# Learn the vocabulary and IDF weights from the training data only.
# fit_transform() learns the text patterns and converts comments into numbers.
# Fitting only on training data prevents information leakage from the test set.
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform the testing comments using the vocabulary learned from training.
# transform() converts text into numerical features without relearning vocabulary.
# This helps prevent information leakage from the test dataset.
X_test_tfidf = tfidf.transform(X_test)

# SECTION 6: BUILD THE LOGISTIC REGRESSION MODEL

# Create a Logistic Regression classifier for Technology prediction.
# max_iter=1000 allows additional iterations for model convergence.
# class_weight="balanced" adjusts class weights based on their frequencies.
# random_state=42 helps make model behavior reproducible.
logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Train the Logistic Regression model using the TF-IDF training features.
# fit() learns relationships between numerical text features and labels.
# X_train_tfidf contains the training comments converted into numbers.
# y_train contains the correct Technology classification labels.
logistic_model.fit(X_train_tfidf, y_train)

# SECTION 7: GENERATE MODEL PREDICTIONS

# Predict Technology labels for the unseen testing comments.
# predict() uses the patterns learned during training.
# Predictions are stored separately from the actual labels for evaluation.
y_pred = logistic_model.predict(X_test_tfidf)

# SECTION 8: EVALUATE MODEL PERFORMANCE

# Display a heading for the Logistic Regression evaluation results.
print("\nLOGISTIC REGRESSION MODEL RESULTS")
print("=" * 45)

# Compare the actual test labels with the model's predictions.
# Precision measures how often predictions for each class are correct.
# Recall measures how many actual examples of each class are identified.
# F1-score combines precision and recall into one metric.
# zero_division=0 prevents undefined metrics from causing warnings.
print(classification_report(y_test, y_pred, zero_division=0))

# SECTION 9: ANALYZE CLASSIFICATION ERRORS

# Create a confusion matrix comparing actual and predicted labels.
# Rows represent actual classifications.
# Columns represent the model's predicted classifications.
# labels specifies the order in which the categories appear.
logistic_cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Non-Technology", "Technology"]
)

# Display the confusion matrix in the terminal.
print("\nLogistic Regression Confusion Matrix:")
print(logistic_cm)

# SECTION 10: ANALYZE MODEL PREDICTION ERRORS

# Create a DataFrame containing the testing comments and their labels.
# reset_index(drop=True) aligns the data using sequential row indexes.
# This allows us to compare actual labels with model predictions.
error_analysis = pd.DataFrame({
    "Comment": X_test.reset_index(drop=True),
    "Actual Label": y_test.reset_index(drop=True),
    "Predicted Label": pd.Series(y_pred)
})

# Identify whether each prediction matches the actual label.
# True indicates a correct prediction; False indicates an error.
error_analysis["Correct Prediction"] = (
    error_analysis["Actual Label"] == error_analysis["Predicted Label"]
)

# Select only the comments that the model classified incorrectly.
# The ~ operator reverses Boolean values, selecting False results.
# .copy() creates a separate DataFrame for analyzing prediction errors.
incorrect_predictions = error_analysis[
    ~error_analysis["Correct Prediction"]
].copy()

# Display the total number of incorrect predictions.
# len() counts the rows in the filtered DataFrame.
print("\nNumber of incorrect Logistic Regression predictions:")
print(len(incorrect_predictions))

# SECTION 11: REVIEW MISCLASSIFIED COMMENTS

# Create a separate copy of the incorrectly classified comments.
# This allows us to prepare a readable preview without changing the original data.
error_preview = incorrect_predictions.copy()

# Create a shorter version of each comment for easier viewing.
# str.slice(0, 150) extracts the first 150 characters of each comment.
# The complete comment remains available in the original column.
error_preview["Comment Preview"] = (
    error_preview["Comment"].str.slice(0, 150)
)

# Display a sample of comments the model classified incorrectly.
# Select the comment preview, actual label, and predicted label.
# head(10) limits the output to the first 10 incorrect predictions.
# to_string(index=False) displays the results without row index numbers.
print("\nSample of Misclassified Comments:")
print(
    error_preview[
        ["Comment Preview", "Actual Label", "Predicted Label"]
    ]
    .head(10)
    .to_string(index=False)
)

# SECTION 12: COUNT CLASSIFICATION ERRORS BY TYPE

# Group incorrect predictions by their actual and predicted labels.
# groupby() organizes records with matching classification combinations.
# size() counts the number of errors in each group.
# This helps distinguish false positives from false negatives.
error_type_counts = (
    incorrect_predictions
    .groupby(["Actual Label", "Predicted Label"])
    .size()
)

# Display the number of errors in each category.
print("\nClassification Errors by Type:")
print(error_type_counts)

# SECTION 13: SAVE MODEL ERROR ANALYSIS

# Construct the path for saving the Logistic Regression error analysis.
# The CSV file will be stored in the project's reports folder.
ERROR_REPORT_PATH = PROJECT_DIR / "reports" / "logistic_regression_errors.csv"

# Save the incorrectly classified comments and their labels.
# index=False prevents pandas from adding an unnecessary index column.
incorrect_predictions.to_csv(ERROR_REPORT_PATH, index=False)

# SECTION 14: BUILD THE LINEAR SUPPORT VECTOR CLASSIFIER

# Create a LinearSVC model to classify Technology-related comments.
# class_weight="balanced" adjusts for differences in class frequencies.
# random_state=42 helps make results reproducible.
# max_iter=5000 allows more iterations for the model to converge.
svc_model = LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=5000
)

# Train the LinearSVC model using the TF-IDF training features.
# fit() learns relationships between numerical text features and labels.
# Using the same training data allows a fair comparison with Logistic Regression.
svc_model.fit(X_train_tfidf, y_train)

# Generate Technology classification predictions using LinearSVC.
# predict() uses the patterns learned during training.
# X_test_tfidf contains the unseen testing comments as numerical features.
# Store predictions separately for comparison with Logistic Regression.
svc_predictions = svc_model.predict(X_test_tfidf)

# SECTION 15: EVALUATE LINEAR SVC PERFORMANCE

# Display a heading to identify the LinearSVC evaluation results.
print("\nLINEAR SVC MODEL RESULTS")
print("=" * 45)

# Compare the actual test labels with the LinearSVC predictions.
# Precision measures how often predictions for each class are correct.
# Recall measures how many actual examples of each class are identified.
# F1-score combines precision and recall into a single metric.
# zero_division=0 handles undefined metrics without warnings.
print(classification_report(y_test, svc_predictions, zero_division=0))

# SECTION 16: PREPARE CROSS-VALIDATION

# Create a stratified 5-fold cross-validation strategy.
# n_splits=5 divides the training data into five groups.
# shuffle=True randomizes the order of observations before splitting.
# random_state=42 makes the fold assignments reproducible.
# Stratification preserves approximately the same class proportions in each fold.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# SECTION 17: BUILD A CROSS-VALIDATION PIPELINE

# Combine text vectorization and classification into one workflow.
# Pipeline fits TF-IDF using only the training portion of each fold.
# This helps prevent data leakage during cross-validation.
# Each step has a name followed by the estimator it uses.
logistic_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# SECTION 18: DEFINE CROSS-VALIDATION METRICS

# Create a dictionary of metrics to evaluate during cross-validation.
# Macro F1 gives equal importance to both classification categories.
# Macro precision and recall help assess performance across classes.
# Accuracy measures the overall proportion of correct predictions.
scoring = {
    "accuracy": "accuracy",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
    "macro_f1": "f1_macro"
}

# SECTION 19: RUN LOGISTIC REGRESSION CROSS-VALIDATION

# Evaluate the Logistic Regression pipeline using five stratified folds.
# X_train contains only the training comments, keeping test data separate.
# y_train contains the corresponding Technology classification labels.
# cv specifies our previously defined five-fold splitting strategy.
# scoring specifies the performance metrics to calculate.
# return_train_score=False reports validation scores without training scores.
logistic_cv_results = cross_validate(
    logistic_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

# SECTION 20: DISPLAY CROSS-VALIDATION RESULTS

# Display a heading for the Logistic Regression cross-validation results.
print("\nLOGISTIC REGRESSION CROSS-VALIDATION RESULTS")
print("=" * 45)

# Calculate the average validation score across the five folds.
# Each metric begins with "test_" in the cross_validate results.
# mean() calculates the average score across all five folds.
# std() measures how much the scores vary between folds.
for metric in scoring:
    scores = logistic_cv_results["test_" + metric]

    print(
        f"{metric}: Mean = {scores.mean():.4f}, "
        f"Std = {scores.std():.4f}"
    )

# SECTION 21: BUILD LINEAR SVC CROSS-VALIDATION PIPELINE

# Combine TF-IDF vectorization and LinearSVC classification.
# Pipeline fits TF-IDF separately within each training fold.
# This prevents validation data from influencing feature extraction.
# The same TF-IDF settings support comparison with Logistic Regression.
svc_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000
    )),
    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=5000
    ))
])

# SECTION 22: RUN LINEAR SVC CROSS-VALIDATION

# Evaluate the LinearSVC pipeline using five stratified folds.
# X_train and y_train contain only training data.
# cv uses the same folds as Logistic Regression for a fair comparison.
# scoring calculates accuracy, macro precision, recall, and F1.
# return_train_score=False reports validation scores only.
svc_cv_results = cross_validate(
    svc_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

# SECTION 23: DISPLAY LINEAR SVC CROSS-VALIDATION RESULTS

# Display a heading for the LinearSVC cross-validation results.
print("\nLINEAR SVC CROSS-VALIDATION RESULTS")
print("=" * 45)

# Calculate the average and standard deviation for each validation metric.
# The "test_" prefix identifies validation scores returned by cross_validate().
# mean() summarizes performance across the five folds.
# std() measures how much performance varies between folds.
for metric in scoring:
    scores = svc_cv_results["test_" + metric]

    print(
        f"{metric}: Mean = {scores.mean():.4f}, "
        f"Std = {scores.std():.4f}"
    )

# SECTION 24: DEFINE HYPERPARAMETERS FOR LOGISTIC REGRESSION

# Create a dictionary of settings to test during cross-validation.
# classifier__C controls the strength of regularization.
# Smaller C values apply stronger regularization.
# Larger C values apply weaker regularization.
# classifier__class_weight controls how the model handles class imbalance.
# None uses equal class weights, while "balanced" adjusts weights by class frequency.
param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]
}

# SECTION 25: CONFIGURE LOGISTIC REGRESSION GRID SEARCH

# Create a grid search to evaluate different Logistic Regression settings.
# estimator specifies the pipeline we want to optimize.
# param_grid contains the hyperparameter combinations to test.
# scoring="f1_macro" prioritizes balanced performance across both classes.
# cv uses our existing five-fold stratified cross-validation strategy.
# n_jobs=-1 allows Scikit-learn to use available CPU cores.
# refit=True trains the best configuration on the full training dataset.
grid_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    refit=True
)

# SECTION 26: RUN LOGISTIC REGRESSION HYPERPARAMETER TUNING

# Fit the grid search using only the training dataset.
# GridSearchCV tests each hyperparameter combination using cross-validation.
# The held-out test dataset remains separate to avoid data leakage.
# After identifying the best settings, refit=True trains the selected
# pipeline using the full training dataset.
grid_search.fit(X_train, y_train)

# SECTION 27: DISPLAY THE BEST HYPERPARAMETER SETTINGS

# Display the hyperparameter combination with the highest Macro F1-score.
# best_params_ contains the settings selected by GridSearchCV.
print("\nBEST LOGISTIC REGRESSION SETTINGS")
print("=" * 45)
print(grid_search.best_params_)

# Display the best average Macro F1-score from cross-validation.
# best_score_ represents the highest mean validation score.
print("\nBest Cross-Validation Macro F1:")
print(round(grid_search.best_score_, 4))

# SECTION 28: RECORD THE BEST MODEL CONFIGURATION

# Store the best model selected by GridSearchCV.
# best_estimator_ contains the fitted pipeline with the selected settings.
# This preserves the tuned model for later evaluation or comparison.
best_logistic_model = grid_search.best_estimator_

# Confirm that the best Logistic Regression model was stored successfully.
# type() identifies the Python object type.
# The result should indicate that the saved model is a Pipeline.
print("\nBest Logistic Regression Model Type:")
print(type(best_logistic_model))

# SECTION 29: EXPERIMENT WITH CHARACTER-LEVEL TF-IDF FEATURES

# Create a Logistic Regression pipeline using character-level TF-IDF.
# analyzer="char_wb" extracts character sequences within word boundaries.
# ngram_range=(3, 5) includes sequences of 3, 4, and 5 characters.
# min_df=2 excludes character sequences appearing in fewer than 2 comments.
# max_features=20000 limits the number of numerical features.
# This experiment tests whether character patterns improve classification.
character_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=20000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# SECTION 30: EVALUATE CHARACTER-LEVEL TF-IDF FEATURES

# Evaluate the character-level Logistic Regression pipeline.
# Use only the training dataset to keep the test set separate.
# The same five-fold cross-validation strategy supports fair comparison.
# scoring calculates accuracy, macro precision, recall, and F1-score.
# return_train_score=False reports validation scores only.
character_cv_results = cross_validate(
    character_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

# SECTION 31: DISPLAY CHARACTER-LEVEL TF-IDF RESULTS

# Display a heading for the character-level cross-validation results.
print("\nCHARACTER-LEVEL TF-IDF CROSS-VALIDATION RESULTS")
print("=" * 45)

# Calculate the average and standard deviation for each validation metric.
# The "test_" prefix identifies validation scores returned by cross_validate().
# mean() summarizes performance across the five folds.
# std() measures how much performance varies between folds.
for metric in scoring:
    scores = character_cv_results["test_" + metric]

    print(
        f"{metric}: Mean = {scores.mean():.4f}, "
        f"Std = {scores.std():.4f}"
    )

# SECTION 32: COMBINE WORD-LEVEL AND CHARACTER-LEVEL TF-IDF

# FeatureUnion combines multiple feature extraction methods.
# Each transformer processes the same text independently.
# The resulting numerical features are joined into one feature matrix.
combined_features = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000
    )),
    ("character_tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=20000
    ))
])

# SECTION 33: BUILD THE COMBINED FEATURE CLASSIFICATION PIPELINE

# Create a pipeline that combines word-level and character-level TF-IDF.
# The features step uses the FeatureUnion defined above.
# The classifier step trains Logistic Regression on the combined features.
# class_weight="balanced" accounts for differences in class frequencies.
# random_state=42 supports reproducibility.
combined_pipeline = Pipeline([
    ("features", combined_features),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# SECTION 34: EVALUATE COMBINED TF-IDF FEATURES

# Evaluate the combined-feature Logistic Regression pipeline.
# Use only the training dataset to keep the test set separate.
# The same five-fold cross-validation strategy supports fair comparison.
# scoring calculates accuracy, macro precision, recall, and F1-score.
# return_train_score=False reports validation scores only.
combined_cv_results = cross_validate(
    combined_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

# SECTION 35: DISPLAY COMBINED TF-IDF CROSS-VALIDATION RESULTS

# Display a heading for the combined-feature model results.
print("\nCOMBINED TF-IDF CROSS-VALIDATION RESULTS")
print("=" * 45)

# Calculate the average and standard deviation for each validation metric.
# The "test_" prefix identifies validation scores returned by cross_validate().
# mean() summarizes performance across the five folds.
# std() measures how much performance varies between folds.
for metric in scoring:
    scores = combined_cv_results["test_" + metric]

    print(
        f"{metric}: Mean = {scores.mean():.4f}, "
        f"Std = {scores.std():.4f}"
    )

# SECTION 36: INVESTIGATE COMMENT LENGTHS BY CLASSIFICATION

# Calculate the number of words in each Reddit comment.
# str.split() separates text into words using whitespace.
# str.len() counts the number of resulting words.
# Store the results in a new column for further analysis.
df["word_count"] = df["Body"].str.split().str.len()

# SECTION 37: COMPARE COMMENT LENGTHS BY TECHNOLOGY CLASSIFICATION

# Group comments by their Technology classification labels.
# describe() calculates count, mean, standard deviation, minimum,
# quartiles, and maximum word counts for each category.
# This helps identify differences in comment lengths between groups.
technology_length_summary = (
    df.groupby("technology_label")["word_count"]
    .describe()
)

# Display the descriptive statistics for each Technology category.
print("\nComment Length Statistics by Technology Classification:")
print(technology_length_summary)

# SECTION 38: EXAMINE COMMENT LENGTHS IN MODEL ERRORS

# Calculate the word count for each comment in the error analysis dataset.
# str.split() separates each comment into words.
# str.len() counts the resulting words.
# This allows us to compare comment lengths for correct and incorrect predictions.
error_analysis["word_count"] = (
    error_analysis["Comment"].str.split().str.len()
)

# SECTION 39: COMPARE COMMENT LENGTHS BY PREDICTION ACCURACY

# Group testing comments by whether the model predicted correctly.
# True represents correct predictions; False represents incorrect predictions.
# describe() summarizes the word-count distribution for each group.
# This helps identify whether comment length is associated with model errors.
error_length_summary = (
    error_analysis.groupby("Correct Prediction")["word_count"]
    .describe()
)

# Display the descriptive statistics for correct and incorrect predictions.
print("\nComment Length Statistics by Prediction Accuracy:")
print(error_length_summary)

# SECTION 40: IDENTIFY COMMENTS FOR ANNOTATION REVIEW

# Select comments labeled Technology that the model predicted as Non-Technology.
# These records are called false negatives.
# Reviewing them may reveal ambiguous language or annotation inconsistencies.
# This step does not change any existing classification labels.
annotation_review = error_analysis[
    (error_analysis["Actual Label"] == "Technology") &
    (error_analysis["Predicted Label"] == "Non-Technology")
].copy()

# Count the Technology comments incorrectly predicted as Non-Technology.
# len() returns the number of rows in the annotation review DataFrame.
# This verifies how many false-negative records require closer examination.
print("\nTechnology Comments Flagged for Annotation Review:")
print(len(annotation_review))

# SECTION 41: SAVE COMMENTS FOR ANNOTATION REVIEW

# Create a file path inside the reports folder.
# This CSV will contain the Technology comments the model failed to identify.
REVIEW_PATH = PROJECT_DIR / "reports" / "technology_annotation_review.csv"

# Save the false-negative comments for closer examination.
# index=False prevents pandas from adding an unnecessary index column.
# The original dataset and classification labels remain unchanged.
annotation_review.to_csv(REVIEW_PATH, index=False)

# SECTION 42: CREATE A MAJORITY-CLASS BASELINE MODEL

# Create a simple baseline classifier for comparison.
# strategy="most_frequent" always predicts the most common training label.
# This model does not learn relationships between Reddit comments and labels.
# It provides a minimum performance benchmark for our machine learning models.
dummy_model = DummyClassifier(
    strategy="most_frequent"
)

# Train the majority-class baseline using the training dataset.
# fit() identifies the most frequently occurring classification label.
# The model ignores text patterns and learns only the class distribution.
# Using training data keeps the test set separate for evaluation.
dummy_model.fit(X_train_tfidf, y_train)

# Generate predictions using the majority-class baseline model.
# predict() assigns the most frequent training label to every test comment.
# These predictions will help us compare our machine learning models
# against a simple strategy that does not analyze comment text.
dummy_predictions = dummy_model.predict(X_test_tfidf)

# SECTION 43: EVALUATE THE MAJORITY-CLASS BASELINE

# Display a heading for the baseline evaluation results.
print("\nMAJORITY-CLASS BASELINE RESULTS")
print("=" * 45)

# Compare the actual testing labels with the baseline predictions.
# Precision measures how often predicted class labels are correct.
# Recall measures how many actual examples of each class are identified.
# F1-score combines precision and recall into a single metric.
# zero_division=0 handles undefined metrics without warnings.
print(classification_report(y_test, dummy_predictions, zero_division=0))

# SECTION 44: DEFINE THE EWD CLASSIFICATION TASK

# Select the Reddit comment text as the input data for EWD classification.
# X_ewd contains the same comment text used in Technology classification.
X_ewd = df["Body"]

# Select the Education and Workforce Development labels as the target.
# y_ewd contains the correct EWD and Non-EWD classifications.
y_ewd = df["ewd_label"]

# SECTION 45: SPLIT EWD DATA INTO TRAINING AND TESTING SETS

# Divide the EWD dataset into 80% training and 20% testing data.
# test_size=0.20 reserves 20% for final model evaluation.
# random_state=42 makes the split reproducible.
# stratify=y_ewd preserves the proportions of EWD and Non-EWD labels.
X_train_ewd, X_test_ewd, y_train_ewd, y_test_ewd = train_test_split(
    X_ewd,
    y_ewd,
    test_size=0.20,
    random_state=42,
    stratify=y_ewd
)

# SECTION 46: VERIFY THE EWD DATA SPLIT

# Display the number of comments assigned to EWD training.
print("\nEWD Training Set Size:")
print(len(X_train_ewd))

# Display the number of comments reserved for EWD testing.
print("\nEWD Testing Set Size:")
print(len(X_test_ewd))

# Check the distribution of EWD and Non-EWD labels in training.
# This helps verify that both classes are represented.
print("\nEWD Training Label Distribution:")
print(y_train_ewd.value_counts())

# Check the distribution of labels in the testing set.
# Stratification should preserve approximately the same class proportions.
print("\nEWD Testing Label Distribution:")
print(y_test_ewd.value_counts())

# SECTION 47: BUILD THE EWD LOGISTIC REGRESSION PIPELINE

# Combine TF-IDF text vectorization with Logistic Regression.
# TF-IDF converts Reddit comments into numerical word features.
# ngram_range=(1, 2) includes individual words and two-word combinations.
# class_weight="balanced" adjusts for the uneven EWD class distribution.
# Pipeline ensures text features are learned only from training data.
ewd_logistic_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# SECTION 48: TRAIN THE EWD LOGISTIC REGRESSION MODEL

# Train the EWD classification pipeline using the training comments.
# fit() learns TF-IDF features and their relationship to EWD labels.
# The pipeline fits the vectorizer using training data only.
# This prevents information from the test set entering model training.
ewd_logistic_pipeline.fit(X_train_ewd, y_train_ewd)

# SECTION 49: GENERATE EWD MODEL PREDICTIONS

# Predict EWD and Non-EWD labels for the unseen testing comments.
# predict() uses the TF-IDF features and patterns learned during training.
# The pipeline automatically transforms the test text before classification.
# Store predictions separately for comparison with the actual EWD labels.
ewd_predictions = ewd_logistic_pipeline.predict(X_test_ewd)

# SECTION 50: EVALUATE EWD LOGISTIC REGRESSION PERFORMANCE

# Display a heading for the EWD classification results.
print("\nEWD LOGISTIC REGRESSION MODEL RESULTS")
print("=" * 45)

# Compare actual EWD labels with the model's predictions.
# Precision measures how often predicted class labels are correct.
# Recall measures how many actual examples of each class are identified.
# F1-score balances precision and recall.
# support shows the number of actual comments in each category.
# zero_division=0 handles undefined metrics without warnings.
print(classification_report(y_test_ewd, ewd_predictions, zero_division=0))

# SECTION 51: EXAMINE EWD CLASSIFICATION ERRORS

# Create a confusion matrix for the EWD Logistic Regression model.
# Rows represent actual classifications.
# Columns represent predicted classifications.
# labels specifies the order of EWD and Non-EWD categories.
ewd_cm = confusion_matrix(
    y_test_ewd,
    ewd_predictions,
    labels=["Non-EWD", "EWD"]
)

# Display the EWD confusion matrix.
print("\nEWD Logistic Regression Confusion Matrix:")
print(ewd_cm)

# SECTION 52: EVALUATE EWD MODEL USING CROSS-VALIDATION

# Evaluate the EWD Logistic Regression pipeline across five stratified folds.
# Use only the EWD training dataset to keep the test set separate.
# The same cross-validation strategy supports consistent evaluation.
# scoring calculates accuracy, macro precision, recall, and F1-score.
# return_train_score=False reports validation scores only.
ewd_cv_results = cross_validate(
    ewd_logistic_pipeline,
    X_train_ewd,
    y_train_ewd,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

# SECTION 53: DISPLAY EWD CROSS-VALIDATION RESULTS

# Display a heading for the EWD cross-validation results.
print("\nEWD LOGISTIC REGRESSION CROSS-VALIDATION RESULTS")
print("=" * 45)

# Calculate the average and standard deviation for each validation metric.
# The "test_" prefix identifies validation scores from cross_validate().
# mean() summarizes performance across the five folds.
# std() measures how much performance varies between folds.
for metric in scoring:
    scores = ewd_cv_results["test_" + metric]

    print(
        f"{metric}: Mean = {scores.mean():.4f}, "
        f"Std = {scores.std():.4f}"
    )

# SECTION 54: CREATE THE EWD MAJORITY-CLASS BASELINE

# Create a baseline classifier for the EWD classification task.
# strategy="most_frequent" always predicts the most common training label.
# Since Non-EWD is the majority category, the model will predict Non-EWD.
# This provides a benchmark for evaluating our EWD machine learning models.
ewd_dummy_model = DummyClassifier(
    strategy="most_frequent"
)

# SECTION 55: TRAIN THE EWD MAJORITY-CLASS BASELINE

# Fit the baseline classifier using the EWD training dataset.
# fit() identifies the most frequently occurring classification label.
# The model ignores text patterns and learns only the class distribution.
# Using training data keeps the test set separate for evaluation.
ewd_dummy_model.fit(X_train_ewd, y_train_ewd)

# SECTION 56: GENERATE EWD BASELINE PREDICTIONS

# Predict labels for the EWD testing dataset using the baseline model.
# predict() assigns the most frequent training label to every test comment.
# Since Non-EWD is the majority class, all predictions should be Non-EWD.
# These predictions will help us evaluate whether Logistic Regression
# performs better than a simple majority-class strategy.
ewd_dummy_predictions = ewd_dummy_model.predict(X_test_ewd)

# SECTION 57: EVALUATE THE EWD MAJORITY-CLASS BASELINE

# Display a heading for the EWD baseline evaluation results.
print("\nEWD MAJORITY-CLASS BASELINE RESULTS")
print("=" * 45)

# Compare actual EWD labels with the baseline predictions.
# Precision measures how often predicted labels are correct.
# Recall measures how many actual examples of each class are identified.
# F1-score balances precision and recall.
# zero_division=0 handles undefined metrics without warnings.
print(classification_report(
    y_test_ewd,
    ewd_dummy_predictions,
    zero_division=0
))

# SECTION 58: CREATE THE EWD ERROR ANALYSIS DATAFRAME

# Combine testing comments, actual labels, and predicted labels.
# reset_index(drop=True) aligns the data using sequential row indexes.
# This makes it easier to compare predictions with the correct labels.
ewd_error_analysis = pd.DataFrame({
    "Comment": X_test_ewd.reset_index(drop=True),
    "Actual Label": y_test_ewd.reset_index(drop=True),
    "Predicted Label": pd.Series(ewd_predictions)
})

# Identify whether each prediction matches the actual classification.
# True indicates a correct prediction; False indicates an error.
ewd_error_analysis["Correct Prediction"] = (
    ewd_error_analysis["Actual Label"] ==
    ewd_error_analysis["Predicted Label"]
)

# SECTION 59: IDENTIFY INCORRECT EWD PREDICTIONS

# Select comments where the predicted label differs from the actual label.
# The ~ operator reverses Boolean values, selecting False results.
# .copy() creates a separate DataFrame for reviewing classification errors.
ewd_incorrect_predictions = ewd_error_analysis[
    ~ewd_error_analysis["Correct Prediction"]
].copy()

# Display the number of incorrectly classified EWD testing comments.
# len() counts the rows in the filtered DataFrame.
print("\nNumber of Incorrect EWD Predictions:")
print(len(ewd_incorrect_predictions))

# SECTION 60: SAVE EWD ERROR ANALYSIS RESULTS

# Construct the file path for saving the EWD classification errors.
# The CSV file will be stored in the project's reports folder.
EWD_ERROR_PATH = PROJECT_DIR / "reports" / "ewd_classification_errors.csv"

# Save the incorrectly classified comments and their labels.
# index=False prevents pandas from adding an unnecessary index column.
# The original dataset and classification labels remain unchanged.
ewd_incorrect_predictions.to_csv(EWD_ERROR_PATH, index=False)

# SECTION 61: EXTRACT EWD MODEL FEATURES

# Access the trained TF-IDF vectorizer inside the pipeline.
# named_steps retrieves a component using its assigned name.
ewd_vectorizer = ewd_logistic_pipeline.named_steps["tfidf"]

# Access the trained Logistic Regression classifier.
# This contains the coefficients learned during training.
ewd_classifier = ewd_logistic_pipeline.named_steps["classifier"]

# Retrieve the words and phrases used as model features.
# get_feature_names_out() returns the vocabulary in feature order.
ewd_feature_names = ewd_vectorizer.get_feature_names_out()

# SECTION 62: EXTRACT EWD FEATURE COEFFICIENTS

# Retrieve the coefficients learned by Logistic Regression.
# Each coefficient represents a feature's contribution
# toward one of the two classification categories.
# For binary classification, coef_[0] contains one weight per feature.
ewd_coefficients = ewd_classifier.coef_[0]

# Display the order of the classification labels.
# This helps us correctly interpret positive and negative coefficients.
print("\nEWD Model Class Order:")
print(ewd_classifier.classes_)

# SECTION 63: ORGANIZE EWD FEATURE COEFFICIENTS

# Create a DataFrame containing each feature and its model coefficient.
# Negative coefficients favor EWD; positive coefficients favor Non-EWD.
# This allows us to sort features by their influence on predictions.
ewd_feature_importance = pd.DataFrame({
    "Feature": ewd_feature_names,
    "Coefficient": ewd_coefficients
})

# Sort coefficients from most negative to most positive.
# Features at the top are most strongly associated with EWD.
# Features at the bottom are most strongly associated with Non-EWD.
ewd_feature_importance = ewd_feature_importance.sort_values(
    by="Coefficient",
    ascending=True
)

# SECTION 64: DISPLAY THE TOP EWD FEATURES

# Display the 15 features with the most negative coefficients.
# Because EWD is the first class, negative coefficients favor EWD.
# These features have the strongest learned association with EWD.
# This does not necessarily mean they are reliable EWD indicators.
print("\nTOP 15 FEATURES ASSOCIATED WITH EWD")
print("=" * 45)

print(ewd_feature_importance.head(15).to_string(index=False))

# SECTION 65: DISPLAY THE TOP NON-EWD FEATURES

# Display the 15 features with the most positive coefficients.
# Positive coefficients favor the Non-EWD classification.
# tail(15) selects the largest coefficients from the sorted DataFrame.
# Sorting again displays the strongest Non-EWD associations first.
top_non_ewd_features = ewd_feature_importance.tail(15).sort_values(
    by="Coefficient",
    ascending=False
)

print("\nTOP 15 FEATURES ASSOCIATED WITH NON-EWD")
print("=" * 45)

print(top_non_ewd_features.to_string(index=False))

# SECTION 66: SELECT EWD FEATURES FOR FREQUENCY ANALYSIS

# Select features from both sides of the Logistic Regression model.
# These include words and phrases associated with EWD and Non-EWD.
# We will examine how frequently they appear in each training class.
# This helps us investigate whether the features distinguish categories.
ewd_features_to_examine = [
    "second",
    "friend",
    "water",
    "facebook marketplace",
    "google",
    "phone",
    "www",
    "https",
    "use",
    "help"
]

# SECTION 67: TRANSFORM EWD TRAINING COMMENTS

# Convert the EWD training comments into a TF-IDF feature matrix.
# transform() uses the vocabulary learned during model training.
# Unlike fit_transform(), it does not relearn the vocabulary.
# Each row represents a comment, and each column represents a feature.
ewd_train_features = ewd_vectorizer.transform(X_train_ewd)

# SECTION 68: IDENTIFY EWD FEATURE COLUMN POSITIONS

# Create a dictionary that connects each feature name to its column index.
# enumerate() assigns a numerical position to every vocabulary feature.
# This lets us locate selected words and phrases in the TF-IDF matrix.
ewd_feature_lookup = {
    feature: index
    for index, feature in enumerate(ewd_feature_names)
}

# SECTION 69: IDENTIFY TRAINING ROWS BY EWD CLASS

# Convert the training labels into a NumPy array.
# This preserves their order alongside the TF-IDF matrix rows.
ewd_train_labels = y_train_ewd.to_numpy()

# Create Boolean masks for the two classification categories.
# True identifies rows belonging to the specified category.
# These masks let us count feature occurrences separately.
ewd_class_mask = ewd_train_labels == "EWD"
non_ewd_class_mask = ewd_train_labels == "Non-EWD"

# SECTION 70: PREPARE EWD FEATURE FREQUENCY RESULTS

# Create an empty list to store feature frequency information.
# Each entry will contain a feature and its occurrence counts
# in EWD and Non-EWD training comments.
# We will convert this list into a DataFrame after counting.
ewd_feature_frequency_results = []

# SECTION 71: COUNT EWD FEATURE OCCURRENCES

# Examine each selected word or phrase.
for feature in ewd_features_to_examine:

    # Check whether the feature exists in the trained vocabulary.
    if feature in ewd_feature_lookup:

        # Find the column corresponding to the selected feature.
        feature_index = ewd_feature_lookup[feature]

        # Identify comments containing the feature.
        # A TF-IDF value greater than zero indicates its presence.
        feature_present = (
            ewd_train_features[:, feature_index].toarray().ravel() > 0
        )

        # Count how many EWD comments contain the feature.
        ewd_count = (feature_present & ewd_class_mask).sum()

        # Count how many Non-EWD comments contain the feature.
        non_ewd_count = (feature_present & non_ewd_class_mask).sum()

        # Store the results for later comparison.
        ewd_feature_frequency_results.append({
            "Feature": feature,
            "EWD Count": int(ewd_count),
            "Non-EWD Count": int(non_ewd_count)
        })

# SECTION 72: CREATE EWD FEATURE FREQUENCY TABLE

# Convert the stored feature counts into a pandas DataFrame.
# Each row represents a selected word or phrase.
# The columns show how many EWD and Non-EWD comments contain it.
ewd_feature_frequency_df = pd.DataFrame(
    ewd_feature_frequency_results
)

# Display the feature frequency comparison.
# to_string(index=False) prints the complete table without row indexes.
print("\nEWD FEATURE FREQUENCY COMPARISON")
print("=" * 45)

print(ewd_feature_frequency_df.to_string(index=False))

# SECTION 73: CALCULATE EWD FEATURE OCCURRENCE PERCENTAGES

# Calculate the percentage of EWD training comments containing each feature.
# Divide the feature count by the total number of EWD training comments.
# Multiplying by 100 converts the proportion into a percentage.
ewd_feature_frequency_df["EWD Percentage"] = (
    ewd_feature_frequency_df["EWD Count"] /
    ewd_class_mask.sum()
) * 100

# Calculate the percentage of Non-EWD comments containing each feature.
# This makes the two categories comparable despite class imbalance.
ewd_feature_frequency_df["Non-EWD Percentage"] = (
    ewd_feature_frequency_df["Non-EWD Count"] /
    non_ewd_class_mask.sum()
) * 100

# SECTION 74: DISPLAY EWD FEATURE OCCURRENCE PERCENTAGES

# Display the percentage of comments containing each selected feature.
# round(2) makes the results easier to read.
# These percentages allow comparison between differently sized classes.
print("\nEWD FEATURE OCCURRENCE PERCENTAGES")
print("=" * 45)

print(
    ewd_feature_frequency_df[
        ["Feature", "EWD Percentage", "Non-EWD Percentage"]
    ].round(2).to_string(index=False)
)

