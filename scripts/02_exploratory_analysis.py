# SECTION 1: IMPORT REQUIRED LIBRARIES

# Import pandas to load, organzie, and analyze tabular data.
import pandas as pd

# Import Path to construct file locations without hard-coding personal paths.
from pathlib import Path

# Import Matplotlib's pyplot module to create data visualizations.
# The alias plt provides a shorter way to access plotting functions.
import matplotlib.pyplot as plt

# Import Seaborn to create statistical visualizations.
# Seaborn builds on Matplotlib and provides functions such as heatmap().
import seaborn as sns

# SECTION 2: LOAD THE CLEANED DATASET

# Identify the main project folder by moving up two levels from this script.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Construct the path to the cleaned dataset in the data folder.
# This ensures our EDA uses the cleaned data rather than the original CSV.
DATA_PATH = PROJECT_DIR / "data" / "cleaned_reddit_comments.csv"

# Load the cleaned CSV file into a pandas DataFrame.
# A DataFrame stores data in rows and columns for analysis.
# The variable df will represent our cleaned Reddit dataset.
df = pd.read_csv(DATA_PATH)

# Display a heading to identify the exploratory analysis.
print("SAN ANTONIO COMMUNITY NLP ANALYSIS")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 45)

# Confirm the number of rows and columns loaded.
# We expect 992 rows and 3 columns.
print("\nCleaned dataset shape:")
print(df.shape)

# SECTION 3: ANALYZE CLASS DISTRIBUTIONS

# Count the number of comments assigned to each Technology category.
# value_count() returns the frequency of each unique classification.
# Thses counts help us understand whether our dataset is balanced.
technology_counts = df["technology_label"].value_counts()

# Display the Technology classification counts.
print("\nTechnology Classification Distribution:")
print(technology_counts)

# Calculate the percentage of comments in each Technology category.
# normalize=True returns proportions instead of raw counts.
# Multiplying by 100 converts proportions into percentages.
# round(2) displays the results to two decimal places.
technology_percentages = (
    df["technology_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Display the percentage distribution of Technology classifications.
print("\nTechnology Classification Percentages:")
print(technology_percentages)

# Count comments in each Education and Workforce development category.
# value_counts() returns the number of records assigned to each label.
# These counts help us identify potential class imbalance.
ewd_counts = df["ewd_label"].value_counts()

# Display the EWD classification counts.
print("\nEducation and Workforce Development Distribution:")
print(ewd_counts)

# Calculate the percentage of comments in each EWD category.
# normalize=True converts the category counts into proportions.
# mul(100) converts those proportions inot percentages.
# round(2) rounds the percentages to two decimal places.
ewd_percentages = (
    df["ewd_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Display the percatage distribution of EWD classifications.
print("\nEducations and Workforce Development Percentages:")
print(ewd_percentages)

# SECTION 4: ANALYZE COMMENT LENGTHS

# Calculate the number of characters in each Reddit comment.
# str.len() counts characters, including letters, numbers, spaces, and punctuation.
# Store the results in a new column named characte_count.
df["character_count"] = df["Body"].str.len()

# Calculate the number of words in each Reddit comment.
# str.split() separates the text into words usiing whitespace.
# str.len() counts the number of resulting words.
# Store the results in a new column named word_count.
df["word_count"] = df["Body"].str.split().str.len()

# Calculate descriptive statistics for comment character and word counts.
# describe() summarizes the count, mean, standard deviation, minimum,
# quartiles (25%, 50%, 75%), and maximum for numeric columns.
# These statistics help identify typical comment legnths and extreme values.
comment_length_summary = df[
    ["character_count", "word_count"]
].describe()

# Display the descriptive statistics in the terminal.
print("\nComment Length Descriptive Statistics:")
print(comment_length_summary)

# SECTION 5: COMPARE COMMENT LENGTHS BY CLASSIFICATION

# Group comments by their Technology classification.
# Calculate descriptive statistics for word counts within each category.
# This helps us compare the typical length and variation of comments. 
technology_word_summary = (
    df.groupby("technology_label")["word_count"]
    .describe()
)

# Display word-count statistics for each Technology category.
print("\nWord Count Statistics by Technology Classification:")
print(technology_word_summary)

# Compare word-count distributions across EWD classifications.
# groupby() separates comments into EWD and Non-EWD catgories.
# describ() calculates descriptive statistics for each category.
# This helps identify differences in comment length between groups.
ewd_word_summary = (
    df.groupby("ewd_label")["word_count"]
    .describe()
)

# Display word-count statistics for both EWD categories.
print("\nWord Count Statistics by EWD Classifications:")
print(ewd_word_summary)

# SECTION 6: EXAMINE RELATIONSHIPS BETWEEN CLASSIFICATIONS

# Create a contigency table comparing Technology and EWD labels.
# pd.crosstab() counts observations for each combination categories.
# This helps identify how frequently the two classifications overlap.
classification_overlap = pd.crosstab(
    df["technology_label"],
    df["ewd_label"]
)

# Display the contingency table.
print("\nTechnology and EWD Classification Overlap:")
print(classification_overlap)

# Calculate EWD Classification percenages within each Technology category.
# normalize="index" divides each row by its total.
# Multiplying by 100 converts proportions into percentages.
# round(2) rounds the results to two decimal places.
overlap_percentages = (
    pd.crosstab(
        df["technology_label"],
        df["ewd_label"],
        normalize="index"
    )
    .mul(100)
    .round(2)
)

# Display the row percentages for each Technology classification.
print("\nTechnology and EWD Overlap Percentages:")
print(overlap_percentages)

# SECTION 7: VISUALIZE TECHNOLOGY CLASS DISTRIBUTION

# Count comments in each Tecnology classification.
# value_counts() returns the number of comments for each label.
# These counts will determine the height of each bar in our chart.
technology_chart_data = df["technology_label"].value_counts()

# Create a bar chart showing the number of comments in each Technology category.
# figsize=(8, 5) sets the chart dimensions in inches.
# kind="bar" creates a vertical bar chart.
# The chart uses the classification labels along the horizontal axis.
technology_chart_data.plot(
    kind="bar",
    figsize=(8, 5)
)

# Add a descriptive title explaining what the chart represents.
# fontsize=14 controls the size of the title text.
plt.title(
    "Distribution of Technology-Related Reddit Comments",
    fontsize=14
)

# Label the horizontal axis to identify the classification categories.
# fontsize=11 controls the size of the axis label.
plt.xlabel("Technology Classification", fontsize=11)

# Label the vertical axis to explain what the bar heights represent.
# The vertical axis measures the number of comments in each category.
plt.ylabel("Number of Comments", fontsize=11)

# Keep the category labels horizontal for easier reading.
# rotation=0 prevents the labels from appearing at an angle.
plt.xticks(rotation=0)

# Automatically adjust spacing so titles and labels fit within the chart.
# tight_layout() helps prevent text from being cut off when saving.
plt.tight_layout()

# Construct the file path for saving the Technology distribution chart.
# The image will be stored in the project's visualizations folder.
TECH_CHART_PATH = PROJECT_DIR / "visualizations" / "technology_distribution.png"

# Save the chart as a high-resolution PNG image.
# dpi=300 produces a high-quality image suitable for reports.
# bbox_inches="tight" helps prevent labels from being cut off.
plt.savefig(
    TECH_CHART_PATH,
    dpi=300,
    bbox_inches="tight"
)

# Display the completed Technology distribution chart.
# plt.show() opens the visualization so we can inspect it.
plt.show()

# SECTION 8: VISUALIZE EWD CLASS DISTRIBUTION

# Count the number of comments in each EWD classification category.
# value_counts() calculates the frequency of each label.
# These values will determine the heights of the bars in our chart.
ewd_chart_data = df["ewd_label"].value_counts()

# Create a vertical bar chart showing EWD classification counts.
# kind="bar" specifies a vertical bar chart.
# figsize=(8, 5) sets the chart width and height in inches.
ewd_chart_data.plot(
    kind="bar",
    figsize=(8, 5)
)

# Add a descriptive title explaining what the EWD chart represents.
# fontsize=14 controls the size of the title text.
plt.title(
    "Distribution of Education and Workforce Development Comments",
    fontsize=14
)

# Label the horizontal axis to identify the EWD classification categories.
# fontsize=11 controls the size of the axis label.
plt.xlabel("EWD Classification", fontsize=11)

# Label the vertical axis to show the number of comments in each category.
plt.ylabel("Number of Comments", fontsize=11)

# Keep the category labels horizontal for easier reading.
plt.xticks(rotation=0)

# Automatically adjust spacing so titles and labels fit within the chart.
# tight_layout() helps prevent text from being cut off.
plt.tight_layout()

# Construct the file path for saving the EWD distribution chart.
# The image will be stored in the project's visualizations folder.
EWD_CHART_PATH = PROJECT_DIR / "visualizations" / "ewd_distribution.png"

# Save the chart as a high-resolution PNG image.
# dpi=300 produces a high-quality image suitable for reports.
# bbox_inches="tight" helps prevent labels from being cut off.
plt.savefig(
    EWD_CHART_PATH,
    dpi=300,
    bbox_inches="tight"
)

# Display the completed EWD distribution chart.
# plt.show() opens the visualization so we can inspect it.
plt.show()

# SECTION 9: VISUALIZE COMMENT LENGTH DISTRIBUTION

# Create a histogram showing the distribution of comment word counts.
# A histogram groups numeric values into intervals called bins.
# bins=30 divides the word-count range into 30 intervals.
# figsize=(8, 5) sets teh chart dimensions in inches.
df["word_count"].plot(
    kind="hist",
    bins=30,
    figsize=(8, 5)
)

# Add a descriptive title explaining what the histogram represents.
# fontsize=14 controls the size of the title text.
plt.title(
    "Distribution of Reddit Comment Word Counts",
    fontsize=14
)

# Label the horizontal axis to show the number of words per comment.
plt.xlabel("Number of Words per Comment", fontsize=11)

# Label the vertical axis to show how many comments fall within each interval.
plt.ylabel("Number of Comments", fontsize=11)

# Automatically adjust spacing so the title and axis labels fit properly.
# tight_layout() helps prevent text from being cut off when saving the chart.
plt.tight_layout()

# Construct the file path for saving the comment length histogram.
# The image will be stored in the project's visualizations folder.
HIST_CHART_PATH = PROJECT_DIR / "visualizations" / "comment_length_histogram.png"

# Save the histogram as a high-resolution PNG image.
# dpi=300 produces a high-quality image suitable for reports.
# bbox_inches="tight" helps prevent labels from being cut off.
plt.savefig(
    HIST_CHART_PATH,
    dpi=300,
    bbox_inches="tight"
)

# Display the completed comment length histogram.
# plt.show() opens the visualization so we can inspect it.
plt.show()

# SECTION 10: VISUALIZE TECHNOLOGY AND EWD OVERLAP

# Create a new figure for the classification overlap heatmap.
# figsize=(8, 5) sets the chart dimensions in inches.
plt.figure(figsize=(8, 5))

# Create a heatmap using the Technology and EWD classification counts.
# annot=True displays the numerical values inside each cell.
# fmt="d" formats the values as whole numbers.
# cmap="Blues" uses a blue color gradient to represent counts.
sns.heatmap(
    classification_overlap,
    annot=True,
    fmt="d",
    cmap="Blues"
)

# Add a descriptive title explaining what the heatmap represents.
# fontsize=14 controls the size of the title text.
plt.title(
    "Technology and EWD Classification Overlap",
    fontsize=14
)

# Label the horizontal axis to identify the EWD classification categories.
plt.xlabel("EWD Classification", fontsize=11)

# Label the vertical axis to identify the Technology classification categories.
plt.ylabel("Technology Classification", fontsize=11)

# Automatically adjust spacing so the title and axis labels fit properly.
# tight_layout() helps prevent text from being cut off when saving the chart.
plt.tight_layout()

# Construct the file path for saving the classification overlap heatmap.
# The image will be stored in the project's visualizations folder.
HEATMAP_PATH = PROJECT_DIR / "visualizations" / "classification_overlap_heatmap.png"

# Save the heatmap as a high-resolution PNG image.
# dpi=300 produces a high-quality image suitable for reports.
# bbox_inches="tight" helps prevent labels from being cut off.
plt.savefig(
    HEATMAP_PATH,
    dpi=300,
    bbox_inches="tight"
)

# Display the completed Technology and EWD overlap heatmap.
# plt.show() opens the visualization so we can inspect it.
plt.show()

