
# Analyzing Data with Pandas and Visualizing Results with Matplotlib

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


# Task 1: Load and Explore the Dataset

print("Loading the Iris dataset...")

try:
    # Load the Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame

    print("\nDataset loaded successfully!\n")
    print("First 5 rows of the dataset:")
    print(df.head())

except FileNotFoundError:
    print("Error: Dataset file not found. Please check the path or filename.")
except Exception as e:
    print(f"An error occurred while loading the dataset: {e}")

# Check data structure and missing values
print("\nDataset Info:")
print(df.info())

print("\nMissing Values in Each Column:")
print(df.isnull().sum())

# Clean the dataset (if any missing values exist)
df = df.dropna()


# Task 2: Basic Data Analysis

# Basic statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Group by species and compute mean values
grouped = df.groupby("target").mean()
print("\nMean measurements for each species:")
print(grouped)

# Replace numeric target with actual species names for clarity
df["species"] = df["target"].apply(lambda x: iris.target_names[x])

# Identify patterns or findings
print("\nObservations:")
print("- Setosa species tend to have smaller petal lengths and widths.")
print("- Virginica species generally have larger petal and sepal dimensions.")
print("- Versicolor falls between Setosa and Virginica in most measurements.")


# Task 3: Data Visualization


sns.set(style="whitegrid")

# 1. Line Chart: Example trend of sepal length values
plt.figure(figsize=(8, 4))
plt.plot(df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart - Sepal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.tight_layout()
plt.show()

# 2. Bar Chart: Average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="muted")
plt.title("Bar Chart - Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.tight_layout()
plt.show()

# 3. Histogram: Distribution of sepal width
plt.figure(figsize=(6, 4))
plt.hist(df["sepal width (cm)"], bins=10, color="skyblue", edgecolor="black")
plt.title("Histogram - Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(6, 4))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot - Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.tight_layout()
plt.show()


# Findings and Insights

print("\nKey Findings:")
print("1. Setosa has distinctly smaller petal measurements compared to other species.")
print("2. Virginica has the largest petal and sepal sizes, making it easier to distinguish.")
print("3. Sepal and petal lengths show a strong positive correlation, especially in Virginica.")
print("4. The dataset is clean and well-structured for analysis and visualization.")
