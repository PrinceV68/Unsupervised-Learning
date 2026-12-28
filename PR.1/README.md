<div align="center">

# Mall Customer Segmentation

### Unsupervised Learning · Practical Report 1

*Customer behaviour analysis using K-Means, Hierarchical Clustering and DBSCAN*

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](UL_PR1.ipynb)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-200_Customers-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](Mall_Customers.csv)

**Prince Vaghasiya** · Red & White Skill Education

[Overview](#overview) · [Dataset](#dataset) · [Workflow](#project-workflow) · [Algorithms](#algorithms) · [Results](#results) · [Screenshots](#screenshots) · [Setup](#setup) · [Video](#video)

</div>

---

## Overview

This project groups mall customers based on their annual income and spending score using unsupervised machine learning. Three clustering algorithms are compared to understand customer behaviour and identify useful customer segments.

- **Dataset:** 200 customer records
- **Main features:** Annual Income and Spending Score
- **Algorithms:** K-Means, Hierarchical Clustering and DBSCAN

[View dataset on Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) · [Open the notebook](UL_PR1.ipynb) · [Download HTML export](UL_PR1.html)

## Project objective

Customer segmentation helps businesses understand how different customers shop. Two people with similar annual incomes may have very different spending scores, so treating every customer as one group may miss useful patterns.

The main objectives of this practical are to:

- Understand the distribution and relationship of customer features using EDA.
- Prepare numeric data for distance-based clustering.
- Select a suitable number of clusters using the elbow and silhouette plots.
- Compare the behaviour of three different clustering algorithms on the same dataset.
- Interpret the groups and suggest possible marketing strategies.

## Dataset

The dataset contains **200 rows and 5 original columns**, with no missing values or duplicate rows.

| Column | Description | Role in project |
|---|---|---|
| CustomerID | Unique customer identifier | Dropped in preprocessing |
| Gender | Male or Female | Label encoded as 0 or 1 |
| Age | Customer age in years | Standardized |
| Annual Income (k$) | Annual income in thousands of dollars | Main clustering feature |
| Spending Score (1-100) | Mall-assigned customer spending score | Main clustering feature |

### Dataset summary

| Feature | Minimum | Maximum | Average |
|---|---:|---:|---:|
| Age | 18 | 70 | 38.85 |
| Annual Income (k$) | 15 | 137 | 60.56 |
| Spending Score | 1 | 99 | 50.20 |

The dataset includes 112 female and 88 male customers. These basic statistics help understand the feature ranges before applying scaling and clustering.

### Data preparation

The column names are simplified to `Annual_Income` and `Spending_Score`, and `StandardScaler` is applied to the three numerical features. Gender is kept as a binary column. Income and spending score are selected for the main clustering because customer groups can be viewed directly in two dimensions.

<details>
<summary><b>Why is scaling needed?</b></summary>

Clustering algorithms use distance between data points. When features have different ranges, a feature with larger values may have more influence on the distance. Standardization gives the numerical features a comparable scale with a mean near zero and a standard deviation near one.

</details>

## Project workflow

1. Load the dataset and perform exploratory data analysis.
2. Encode categorical data and scale numerical features.
3. Find the best number of clusters using the Elbow Method and Silhouette Score.
4. Apply K-Means, Ward Hierarchical Clustering and DBSCAN.
5. Compare model performance and identify customer segments.

### Practical task breakdown

| Task | Work completed | Main output |
|---|---|---|
| 01 | Data loading and EDA | Dataset summary, distributions and correlations |
| 02 | Feature scaling and selection | Scaled data and two-feature dataset |
| 03 | K-Means clustering | Elbow, silhouette, cluster centres and profiles |
| 04 | Hierarchical clustering | Dendrogram, cluster profiles and comparison |
| 05 | DBSCAN clustering | Distance plot, parameter trials and noise points |
| 06 | Model comparison | Metrics, three-panel plot and customer groups |
| 07 | Final checks | Data and model result checks |

<details>
<summary><b>EDA observations</b></summary>

- The original dataset contains no missing values or duplicate rows.
- Age and spending score have a modest negative correlation, around −0.33.
- Annual income and spending score have almost no linear correlation, yet their scatter plot shows visible groups.
- Income and spending score are used to compare all three clustering models on the same two features.

</details>

## Implementation details

The notebook uses pandas for data loading and preprocessing, seaborn and Matplotlib for data visualization, and scikit-learn for clustering. SciPy is used to generate the Ward linkage matrix and dendrogram.

### Model configuration

| Model | Parameter | Values used |
|---|---|---|
| K-Means | Number of clusters tested | 1 to 10 |
| K-Means | Random state / initializations | 42 / 10 |
| Hierarchical | Linkage method | Ward |
| Hierarchical | Final clusters | 5 |
| DBSCAN | Epsilon tested | 0.2, 0.3, 0.4, 0.5, 0.6 |
| DBSCAN | Minimum samples tested | 3, 4, 5, 6 |
| DBSCAN | Final parameters | eps = 0.4, min_samples = 5 |

### Notebook outputs

| Variable | Purpose |
|---|---|
| `df` | Cleaned customer data and cluster labels |
| `df_scaled` | Dataset with standardized numerical features |
| `df_2f` | Income and spending score used by the models |
| `results` | DBSCAN parameter search results |
| `metrics` | Final performance comparison |

## Algorithms

<details>
<summary><b>K-Means Clustering</b></summary>

K-Means assigns each customer to the nearest cluster centre. The elbow and silhouette plots suggest **5 clusters**. The black X markers in the plot show the cluster centres.

**Steps:**

1. Train models for different values of `k`.
2. Find the point where inertia starts decreasing more slowly in the elbow plot.
3. Compare the silhouette scores to select the best `k`.
4. Fit the final model and study the average features of each cluster.

**Selected value:** `k = 5` with a silhouette score of **0.5547**.

</details>

<details>
<summary><b>Agglomerative Hierarchical Clustering</b></summary>

Ward linkage combines small groups to build a hierarchy. The dendrogram gives **5 clusters**. After matching the labels, 196 of 200 customer assignments agree with K-Means.

**Steps:**

1. Calculate the Ward linkage matrix from the scaled features.
2. Generate a dendrogram showing the order and height of merges.
3. Cut the tree at the largest gap between merge heights.
4. Train the agglomerative model and compare its groups with K-Means.

Ward provides a visual way to understand how small customer groups combine into larger groups.

</details>

<details>
<summary><b>DBSCAN Clustering</b></summary>

DBSCAN identifies dense groups of customers. With `eps = 0.4` and `min_samples = 5`, it finds **4 clusters** and marks 15 customers as noise.

**Parameter selection:**

- `eps` controls the radius used to find neighbouring points.
- `min_samples` controls the minimum number of points in a neighbourhood for a core point.
- A 4-NN distance plot guides the epsilon search.
- 20 combinations of epsilon and minimum samples are compared.

The selected combination groups 185 customers and leaves 15 as noise.

</details>

### Algorithm comparison

| Feature | K-Means | Hierarchical | DBSCAN |
|---|---|---|---|
| Cluster formation | Nearest centre | Merge groups | Density |
| Number of clusters | Set in advance | Selected using tree cut | Found from the data |
| Noise handling | Assigns all points | Assigns all points | Can mark noise |
| Typical use | Clear compact groups | Exploring relationships | Finding dense or irregular groups |

## Results

| Algorithm | Clusters | Customers scored | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---:|---:|---:|---:|---:|
| **K-Means** | **5** | 200 | **0.5547** | **0.5722** | **248.6493** |
| Hierarchical (Ward) | 5 | 200 | 0.5538 | 0.5779 | 244.4103 |
| DBSCAN | 4 | 185 | 0.4781 | 0.5912 | 146.8880 |

DBSCAN scores exclude the 15 noise points, so its results are based on fewer customers. K-Means is the preferred model for this project because it gives clear customer segments and assigns every customer to a group.

### Feature selection experiment

The notebook also compares K-Means with two and four input features while keeping five clusters.

| Input features | Silhouette score |
|---|---:|
| Income and Spending Score | **0.5547** |
| Gender, Age, Income and Spending Score | 0.3498 |

In this experiment the two-feature model has a clearer separation in its own feature space. These features were retained for the main comparison because they directly represent customer income and spending behaviour and are easy to visualize.

### Evaluation metrics

| Metric | Meaning | Preferred value |
|---|---|---|
| Silhouette Score | How well customers fit their own cluster compared with others | Higher |
| Davies-Bouldin Index | Similarity between clusters | Lower |
| Calinski-Harabasz Index | Separation between groups compared with variation within groups | Higher |

### Result interpretation

- **K-Means:** All 200 customers are assigned to five groups. The centroid-based approach makes the segments easy to describe.
- **Hierarchical:** The dendrogram provides a useful view of how customers are merged. Its five groups closely match K-Means in this dataset.
- **DBSCAN:** Four groups are identified, with 15 customers classified as noise. This represents 7.5% of the dataset and can help flag unusual customer profiles for further review.

## Customer insights

The five K-Means groups show that income and spending score do not always increase together. For instance, the high-income groups have average spending scores near 82 and 17. Different offers can be tested for each group.

<details open>
<summary><b>Customer segments and business ideas</b></summary>

| Customer segment | Customers | Suggested offer |
|---|---:|---|
| Average income and spending | 81 | Return-visit voucher |
| High income, high spending | 39 | Loyalty rewards |
| Low income, high spending | 22 | Bundle discounts |
| High income, low spending | 35 | New-category promotion |
| Low income, low spending | 23 | Budget-friendly offers |

</details>

## Screenshots

Click each section to view its original notebook charts. Each output is shown separately in its original format.

<details>
<summary><b>Exploratory Data Analysis — 3 charts</b></summary>

### Feature distributions
![Feature distributions](screenshots/distributions.png)

*Shows the distribution of age, annual income and spending score among the 200 customers.*

### Pairplot
![Customer feature pairplot](screenshots/pairplot.png)

*Compares features in pairs and helps identify visible customer groups.*

### Correlation heatmap
![Correlation heatmap](screenshots/correlation.png)

*Shows the strength and direction of linear relationships between features.*

</details>

<details>
<summary><b>K-Means — 3 charts</b></summary>

### Elbow Method
![Elbow Method](screenshots/elbow.png)

*The curve begins to flatten around five clusters.*

### Silhouette Score
![Silhouette Score](screenshots/silhouette.png)

*The highest silhouette score occurs at k = 5.*

### K-Means clusters
![K-Means clusters](screenshots/kmeans.png)

*Customer segments are colour coded, with black X markers showing centres.*

</details>

<details>
<summary><b>Hierarchical Clustering — 3 charts</b></summary>

### Ward dendrogram
![Ward dendrogram](screenshots/dendrogram.png)

*The dashed cut line identifies five branches.*

### Hierarchical clusters
![Hierarchical clusters](screenshots/hierarchical.png)

*Shows customer assignments obtained from Ward clustering.*

### K-Means and Ward comparison
![Cluster boundary comparison](screenshots/boundaries.png)

*Compares the boundaries of K-Means and hierarchical clustering.*

</details>

<details>
<summary><b>DBSCAN — 2 charts</b></summary>

### Fourth-neighbour distance plot
![DBSCAN distance plot](screenshots/k-distance.png)

*Helps choose the epsilon search range by showing how neighbour distances change.*

### DBSCAN clusters and noise
![DBSCAN clusters](screenshots/dbscan.png)

*Shows the four density-based groups and black noise crosses.*

</details>

<details open>
<summary><b>Final model comparison</b></summary>

![Comparison of three clustering algorithms](screenshots/comparison.png)

*All three clustering results use the same income and spending score axes.*

</details>

## Validation and reproducibility

The final notebook checks that the scaled feature data contains 200 customer records, numerical features have a mean near zero and standard deviation near one, and all 20 DBSCAN parameter combinations were evaluated. It also checks the expected cluster counts, the number of noise points and the presence of the 12 saved figures.

The K-Means model uses a fixed random state to make the result reproducible. The charts are generated by the notebook and saved in the `screenshots/` folder when the plotting cells run.

## Tools used

![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-4C78A8?style=flat-square)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)

## Project structure

```text
UL_PR1_Submission/
├── UL_PR1.ipynb
├── UL_PR1.html
├── Mall_Customers.csv
├── README.md
├── requirements.txt
├── screenshots/
│   └── 12 chart images
├── video/
│   └── Video-Script-Hinglish.txt
└── submission/
    └── SUBMISSION-GUIDE.txt
```

## Setup

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

Open `UL_PR1.ipynb` in Jupyter Notebook or VS Code and run the cells in order. Keep `Mall_Customers.csv` beside the notebook.

## Project highlights

- Performed exploratory analysis on the original customer data.
- Compared distance-based and density-based clustering methods.
- Used three internal evaluation metrics to study the results.
- Generated 12 visualizations, including a final side-by-side comparison.
- Included an executed notebook and an HTML export for easy review.

## Key learnings

- Clustering can reveal patterns without predefined target labels.
- Scaling is important for algorithms that use distance.
- The choice of cluster count or density parameters affects the result.
- Different clustering methods can produce similar groups while assigning a few customers differently.
- Cluster profiles help connect model results with possible business actions.

## Limitations and future improvements

- This dataset has only 200 records from one mall. Customer segments may change with a different dataset.
- Spending score is a mall-assigned value and does not represent actual sales revenue.
- DBSCAN is sensitive to the neighbourhood distance and minimum samples, particularly in datasets with different group densities.
- In a future version, additional features such as shopping frequency and purchase history could help build more useful customer groups.
- The marketing suggestions can be evaluated through small campaign experiments before they are used more widely.

## Conclusion

This practical compares three clustering methods on 200 mall customers. K-Means and hierarchical clustering each produce five groups, while DBSCAN produces four groups along with noise points. K-Means has a slightly better silhouette score than Ward and offers an understandable starting point for customer segmentation and campaign experiments.

## Video

**Project explanation:** Recording link pending.

[Hinglish explanation script](video/Video-Script-Hinglish.txt)

---

<div align="center">

**Developed by Prince Vaghasiya**

[GitHub Profile](https://github.com/PrinceV68) · [Back to top ↑](#mall-customer-segmentation)

</div>
