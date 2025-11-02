# Experiment-3
import seaborn as sns
import matplotlib.pyplot as plt

# ✅ Load inbuilt Iris dataset
df = sns.load_dataset("iris")
print(df.head())

# ✅ Histogram - distribution of sepal length
plt.figure(figsize=(5,3))
sns.histplot(df['sepal_length'], bins=10, kde=True, color='lightgreen')
plt.title("Distribution of Sepal Length")
plt.show()

# ✅ Scatter Plot - sepal length vs sepal width
plt.figure(figsize=(5,3))
sns.scatterplot(x='sepal_length', y='sepal_width', hue='species', data=df)
plt.title("Sepal Length vs Sepal Width")
plt.show()

# ✅ Correlation Heatmap
plt.figure(figsize=(4,3))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()