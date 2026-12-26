# Import pandas for loading, cleaning, and analyzing structured datasets.
import pandas as pd

# Import Path to locate files and folders across different operating systems.
from pathlib import Path

# Find the main project folder by moving up two levels from this script.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Build the path to the CSV dataset inside the project's data folder.
DATA_PATH = PROJECT_DIR / "data" / "gold_standard_dataset.csv"

# Read the CSV file and store its contents in a pandas DataFrame.
# A DataFrame organizes data into rows and columns, similar to an Excel worksheet.
df = pd.read_csv(DATA_PATH)

# Display a descriptive heading to identify the analysis in the terminal.
# The "=" characters create a visual separator for easier reading.
print("SAN ANTONIO COMMUNITY NLP ANALYSIS")
print("=" * 45)

# Display the dataset dimensions (number of rows and columns).
# df.shape returns a tuple containing (rows, columns).
# This helps verify that the dataset loaded with the expected dimensions.
print("\nDataset shape:")
print(df.shape)

# Display the names of all columns in the dataset.
# df.columns retrieves the column labels.
# .tolist() converts the labels into a standard Python list.
# This helps verify that the expected variables are present.
print("\nColummn names:")
print(df.columns.tolist())

# Check each column for missing (null) values.
# df.isnull() identifies missing values in the DataFrame.
# .sum() counts the missing values in each column.
# Missing data can affect the reliability of our analysis.
print("\nMissing values:")
print(df.isnull().sum())

# Identify rows that are exact duplicates across all columns.
# df.duplicated() marks repreated rows as True, excluding the first occurrence.
# .sum() counts how many rows were marked as duplicates.
# Duplicate records may affect model training and evaluation.
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Count how many comments belong to each Technology classisfication.
# value_counts() calculates the frequency of each unique label.
# This helps identify whether the classification categories are balanced.
# Class imbalance can influence machine learning model performance.
print("\nTechnology label distribution:")
print(df["technology_label"].value_counts())

# Count how many comments belong to each Educations and Workforce Development category.
# value_counts() calculates the frequency of each unique label.
# Comparing these counts helps us identify class imbalance.
# Severe class imbalance may require special attention during model evaluation.
print("\nEducation and Workforce Development label distribution:")
print(df["ewd_label"].value_counts())

# SECTION 2: INVESTIGATE DUPLICATE COMMENTS
# Identify repeated comment text before making any cleaning decisions.
# Repeated text may have identical labels or conflicting classifications.
# I will investigate these records without modifying the original dataset.

# Identify all rows containing repreated comment text.
# subset=["Body"] tells pandas to compare only the comment text.
# keep=False marks every occurrence of a repeated comment as True.
# This includes the first occurrence, not just subsequent duplicates.
duplicate_comments = df[df.duplicated(subset=["Body"], keep=False)]

# Display the number of rows containing repreated comment text.
# len() counts the rows in our filtered DataFrame.
# This includes every occurrence of each repeated comment.
print("\nRows containing repeated comment text:")
print(len(duplicate_comments))

# Display repeated comments alongside their classification labels.
# sort_values() groups identical comment text together for easier comparison.
# to_string() displays the complete table without truncating rows.
# This helps idenfitfy whether repeated comments have conflicting labels.
# print("\nRepeated comments and their labels:")
# print(duplicate_comments.sort_values("Body").to_string(index=False))

# Create a separate copy of the duplicate records for easier viewing.
# .copy() prevents changes to our original duplicate_comments DataFrame.
duplicate_preview = duplicate_comments.copy()

# Create a new column containing only the first 100 characters of each comment.
# .str.slice(0, 100) extracts characters starting at position 0 and ending before 100.
# This makes long Reddit comments easier to examine in the terminal.
duplicate_preview["Comment Preview"] = duplicate_preview["Body"].str.slice(0, 100)

# Display simplified table of repeated comments and their labels. 
# Select only the preview and classification columns to avoid long output.
# sort_values() groups repreated comments together for comparison.
# to_string(index=False) prints the table without DataFrame row numbers.
print("\nDuplicate Comment Summary:")
print(
    duplicate_preview[
        ["Comment Preview", "technology_label", "ewd_label"]
    ]
    .sort_values("Comment Preview")
    .to_string(index=False)
)

# SECTION 3: PREPARE DATA FOR CLEANING
# Create a working copy ot protect the original dataset.
# All future cleaning operations will be performed on this copy.
clean_df = df.copy()

# Remove exact duplicate rows from the working dataset.
# drop_duplicates() keeps the first occurrence of each identical row. 
# All three columns are compared because no subset is specified.
# The original df DataFrame remains unchanged.
clean_df = clean_df.drop_duplicates().copy()

# Verify how many records remain after removing exact duplicates.
# len() counts the number of rows in DataFrame.
# Comparing the original and cleaned datasets shows how many rows were removed.
print("\nDATA CLEANING RESULTS")
print("=" * 45)

print("\nOriginal number of records:")
print(len(df))

print("\nRecords after removing exact duplicates:")
print(len(clean_df))

print("\nNumber of records removed:")
print(len(df) - len(clean_df))

# Identify comment texts associated with multiple Technology labels.
# groupby("Body") groups records containing identical comment text.
# nunique() counts the number of distinct Technology labels per comment.
# A count greater than 1 indicates conflicting classification.
technology_conflicts = (
    clean_df.groupby("Body")["technology_label"]
    .nunique()
)

# Count how many unique comments have conflicting Technology labels.
print("\nComments with conflicting Technology labels:")
print((technology_conflicts > 1).sum())

# Identify the comment texts that have conflicting Technology labels.
# The comparison > 1 selects comments assigned multiple unique labels.
# .index retrieves the comment text associated with those conflicts.
conflicting_texts = technology_conflicts[
    technology_conflicts > 1
].index

# Select all records whose comment text has conflicting Technology labels.
# isin() checks whether each comment appears in out list of conflicting texts.
# .copy() creates an independent DataFrame for reviewing these records.
# This operation does not modify or delete any records.
conflict_review = clean_df[
    clean_df["Body"].isin(conflicting_texts)
].copy()

# Display the classification labels assigned conflicting comments.
# Selecting only the label columns keeps the terminal output readable.
# This allows us to compare classifications without printing lengthy comments.
print("\nConflicting Technology Classifications:")
print(
    conflict_review[
        ["technology_label", "ewd_label"]
    ].to_string(index=False)
)

# DOCUMENTED CLASSIFICATION DECISION
# One repeated comment about COVID-19 vaccination information has 
# conflicting Technology labels.
# According to the annotation guidelines, classification should be
# based on the comments's primary topic rather than individual keywords.
# Because the comment primarily discusses public health information,
# the appropriate classification is Non-Technology.
# We will standardize the conflicting records to this classification.

# Find records containing the comment text with conflicting labels.
# isin() identifies rows matching the comments selected for review.
# .loc[] updates only the Technology labels for those matching rows.
# The original df DataFrame and CSV file remain unchanged.
clean_df.loc[
    clean_df["Body"].isin(conflicting_texts),
    "technology_label"
] = "Non-Technology"

# Verify that all records for the reviewed comment now have consistent labels.
# groupby() groups identical comment texts together.
# nunique() counts the number of distinct Technology labels per comment.
# A result of zero means no conflicting Technology labels remain.
remaining_conflicts = (
    clean_df.groupby("Body")["technology_label"]
    .nunique()
)

print("\nRemaining Technology label conflicts:")
print((remaining_conflicts > 1).sum())

# Remove any exact duplicates created after correcting conflicting labels.
# The corrected records now have identical text and classification labels.
# drop_duplicates() retains one copy of each unique record.
# reset_indext(drop=True) creates a continuous row index starting at zero.
# The original dataset remains unchanged.
clean_df = clean_df.drop_duplicates().reset_index(drop=True)

# Display the number of recors remaining after resolving duplicates.
# len() returns the total number of rows in the cleaned DataFrame.
# This verifies that our cleaning operations produced the expected result.
print("\nRecords after resolving duplicate labels:")
print(len(clean_df))

# Identify comments whose entire text is the Reddit deletion placeholder.
# str.strip() removes leading and trailing whitespace.
# str.lower() makes comparison case-insensitive.
# eq("[deleted]") checks whether the text exactly matches the placeholder.
# This does not remove any records from the dataset.
deleted_mask = (
    clean_df["Body"]
    .str.strip()
    .str.lower()
    .eq("[deleted]")
)

print("\nDeleted comment placeholders:")
print(deleted_mask.sum())

# Remove records containing only the Reddit deletion placeholder.
# The ~ operator reverses the Boolean mask:
# True becomes Fasle, and False becomes True.
# This keeps records that are NOT marked as deleted.
# .copy() creates and independent cleaned DataFrame.
# reset_index(drop=True) resets row numbering after filtering.
clean_df = clean_df[~deleted_mask].copy().reset_index(drop=True)

# Verify the number of records remaining after removing deleted comments.
# This confirms that the cleaning operation worked as expected.
print("\nRecords after removing deleted comments:")
print(len(clean_df))

# Identify comments containing the automated phone-number removal message.
# str.contains() searches for specific phrase within each comments.
# case=False makes the search case-insensitive.
# na=False treats missing text as a non-match.
# This step identifies records without deleting them.
moderation_mask = clean_df["Body"].str.contains(
    "Your comment was removed because it appears to have included a phone number",
    case=False
)

print("\nAutomated moderation messages:")
print(moderation_mask.sum())

# Remove the identified automated moderation message from the working dataset.
# The ~ operator reverses the Boolean mask, keeping non-matching records. 
# .copy() cretes an independent DataFrame after filtering.
# reset_index(drop=True) resets row numbering after the removal.
# The original dataset remains unchanged.
clean_df = clean_df[~moderation_mask].copy().reset_index(drop=True)

# Verify the number of records remaining after removing moderation messages.
# len() returns the total number of rows in the cleaned DataFrame.
# This confirms that our ltest cleaning operation worked expected.
print("\nRecords after removing moderation messages:")
print(len(clean_df))

# SECTION 4: SAVE THE CLEANED DATASET
# Create a separate CSV file containing the cleaned records.
# Saving a new file preserves the original gold-standard dataset.
# index=False prevents pandas from adding an unnecessary row-number column.
CLEAN_DATA_PATH = PROJECT_DIR / "data" / "cleaned_reddit_comments.csv"

clean_df.to_csv(CLEAN_DATA_PATH, index=False)

# SECTION: PREPARE DATASET FOR PRIVACY REVIEW

# Create a separate copy of the cleaned dataset.
# This preserves the original data and classification labels.
# Privacy-related changes will be applied only to this copy.
privacy_review_df = clean_df.copy()
# SECTION: REDACT EMAIL ADDRESSES

# Use a regular expression to identify common email address patterns.
# Replace detected email addresses with a privacy-safe placeholder.
# This changes only the privacy-review copy, not the original dataset.
privacy_review_df["Body"] = privacy_review_df["Body"].str.replace(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "[EMAIL_REDACTED]",
    regex=True
)

# SECTION: REDACT IDENTIFIED SOCIAL MEDIA HANDLE

# Replace the Instagram handle identified during privacy review.
# regex=False treats the handle as literal text, not a pattern.
# Only the privacy-review copy is modified.
privacy_review_df["Body"] = privacy_review_df["Body"].str.replace(
    "@haushusbando",
    "[INSTAGRAM_HANDLE]",
    regex=False
)

# SECTION: TARGETED BUSINESS PHONE NUMBER REDACTION

# Store confirmed business phone numbers for targeted redaction.
# Using exact values prevents unrelated numbers from being modified.
# The list will be populated only after each number is verified.
business_phone_numbers = [
    "(830) 591-7000",
    "(210) 522-0608"
]

# Replace only the phone numbers explicitly listed above.
# regex=False ensures exact text matching.
# This avoids modifying unrelated numerical sequences.
# Check how many comments contain each listed phone number.
# This helps identify formatting differences before redaction.
for phone_number in business_phone_numbers:
    match_count = privacy_review_df["Body"].str.contains(
        phone_number,
        regex=False,
        na=False
    ).sum()

    print("Phone number matches before redaction:", match_count)

for phone_number in business_phone_numbers:
    privacy_review_df["Body"] = privacy_review_df["Body"].str.replace(
        phone_number,
        "[PHONE_REDACTED]",
        regex=False
    )

# SECTION: SAVE PRIVACY-REVIEW DATASET

# Define the location for the privacy-reviewed dataset.
# Save it separately from the original and cleaned datasets.
PRIVACY_REVIEW_PATH = PROJECT_DIR / "data" / "privacy_review_reddit_comments.csv"

# Export the privacy-review copy as a CSV file.
# index=False prevents pandas from adding an unnecessary index column.
# Original classification labels remain unchanged.
privacy_review_df.to_csv(PRIVACY_REVIEW_PATH, index=False)

# SECTION: VERIFY PRIVACY-REVIEW DATASET SIZE

# Count the records in the privacy-review DataFrame.
# This confirms that redaction did not remove any comments.
print("\nPrivacy-Review Dataset Record Count:")
print(len(privacy_review_df))

# SECTION: VERIFY EXPORTED PRIVACY-REVIEW DATASET

# Read the saved CSV back into pandas.
# This checks that the exported file can be loaded successfully.
verified_privacy_df = pd.read_csv(PRIVACY_REVIEW_PATH)

# Display the number of records and columns in the saved file.
print("\nVerified Privacy-Review Dataset Shape:")
print(verified_privacy_df.shape)

# SECTION: VERIFY CLASSIFICATION LABELS

# Compare the original cleaned labels with the privacy-review labels.
# .equals() checks whether both columns contain identical values.
# This ensures privacy redaction affected only comment text.
technology_labels_match = clean_df["technology_label"].equals(
    privacy_review_df["technology_label"]
)

ewd_labels_match = clean_df["ewd_label"].equals(
    privacy_review_df["ewd_label"]
)

# Display the verification results.
print("\nPrivacy-Review Label Verification:")
print("Technology labels unchanged:", technology_labels_match)
print("EWD labels unchanged:", ewd_labels_match)

