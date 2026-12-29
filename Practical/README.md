<a id="top"></a>
<h1 align="center">Customer Segmentation with Machine Learning</h1>
<p align="center"><strong>Online Retail II</strong> &nbsp; · &nbsp; RFM analysis of UK shopping patterns &nbsp; · &nbsp; Prince Vaghasiya</p>
<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-28547A?style=for-the-badge&amp;logo=python&amp;logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-242153?style=for-the-badge&amp;logo=pandas&amp;logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-285A87?style=for-the-badge&amp;logo=numpy&amp;logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-126965?style=for-the-badge&amp;logo=scikitlearn&amp;logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-324C92?style=for-the-badge&amp;logo=scipy&amp;logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-AD461D?style=for-the-badge&amp;logo=jupyter&amp;logoColor=white">
</p>
<p align="center">
  <a href="#segments"><img alt="UK customers 5,350" src="https://img.shields.io/badge/UK%20customers-5%2C350-196C87?style=flat-square&amp;labelColor=27384E"></a>
  <a href="#results"><img alt="Models 3" src="https://img.shields.io/badge/Models-3-5A4DA0?style=flat-square&amp;labelColor=27384E"></a>
  <a href="#segments"><img alt="Segments 4" src="https://img.shields.io/badge/Segments-4-087B65?style=flat-square&amp;labelColor=27384E"></a>
  <a href="#charts"><img alt="Charts 10" src="https://img.shields.io/badge/Charts-10-9B501C?style=flat-square&amp;labelColor=27384E"></a>
</p>
<p align="center">
  <a href="notebooks/CustomerSegmentation_UnsupervisedLearning.ipynb"><b>Open notebook</b></a> &nbsp; · &nbsp;
  <a href="reports/summary_report.md">Read report</a> &nbsp; · &nbsp;
  <a href="#sales">Sales insights</a> &nbsp; · &nbsp;
  <a href="#data">Data</a> &nbsp; · &nbsp;
  <a href="#segments">Segments</a> &nbsp; · &nbsp;
  <a href="#results">Model results</a> &nbsp; · &nbsp;
  <a href="#charts">Charts</a> &nbsp; · &nbsp;
  <a href="#run">Run locally</a> &nbsp; · &nbsp;
  <a href="#predict">Try a prediction</a>
</p>

**1,301 customers accounted for 80% of sales value.** That’s 24.32% of the 5,350 UK customers in the cleaned data. I wanted to see how these customers shop and which groups might respond to different offers.

I used the [Online Retail II dataset from UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) to compare three clustering methods. The data covers December 2009 through early December 2011. Each customer starts without a segment label.

| UK sales rows | Distinct invoices | Customers | Positive sales value |
|---:|---:|---:|---:|
| 725,250 | 33,541 | 5,350 | £14.72 million |

> **Main finding** — Champions made up about one in five customers and generated nearly three quarters of positive sales value. The [segment breakdown](#sales) shows why ranking by spend alone gives a different customer list.

## The business question

Imagine two customers who placed just one order each. One bought a gift last month. The other last visited over a year ago. A recommendation for a related product might help the first customer. For the second, I would test whether a reminder brings them back.

I used **recency, frequency and monetary value (RFM)** to capture those differences. I then compared three ways of grouping customers and checked what each group looked like in days, orders and pounds.

### How the project works

```mermaid
flowchart TD
    A["Online Retail II · Two sheets"] --> B["Keep valid UK purchases"]
    B --> C["One RFM profile per customer"]
    C --> D["Cap large values, transform and scale"]
    D --> E["K-Means"]
    D --> F["Ward clustering"]
    D --> G["DBSCAN"]
    E --> H["Compare scores and customer groups"]
    F --> H
    G --> H
    H --> I["Use K-Means for new profiles"]
```

The notebook keeps two versions of the same customer data. The model learns from scaled features. The report uses the original order counts, days and pounds so the marketing team can interpret each group.

### Three questions to follow through the project

1. [How concentrated are sales?](#sales) Compare the size of each group with the share of sales it generates.
2. [Would another method group the same customers together?](#agreement) Look at the overlap between K-Means and Ward.
3. [What happens when a customer stops ordering?](#experiment) Change only the days since their last purchase and check the saved model’s prediction.

### Follow the analysis in the notebook, cell by cell

The numbers below match the execution counts in the [saved notebook](notebooks/CustomerSegmentation_UnsupervisedLearning.ipynb). Running cells out of order can change those numbers.

| Cells | What to open | What to look for |
|---|---|---|
| 1–4 | Imports and Excel sheets | Check the combined row count and column names. |
| 5–8 | Country and monthly charts, then cleaning | The first charts cover all countries. The later analysis uses the UK subset. |
| 9–12 | Spending and order counts | Find the smallest group of customers that accounts for 80% of sales. |
| 13–20 | RFM and preprocessing | Compare the raw distributions with the transformed values. |
| 21–29 | K-Means | Compare the elbow and silhouette curves, then inspect the four profiles. |
| 30–35 | Hierarchical clustering | Follow the dendrogram cut and compare customer assignments. |
| 36–43 | DBSCAN | Read the parameter grid and investigate the customers labelled −1. |
| 44–46 | Evaluation | Compare the three metrics and the five K-Means runs. |
| 47–49 | Saved models and predictions | Try a new customer profile and check the returned persona. |


[Explore the customer statistics](#statistics) · [Compare the cluster assignments](#agreement) · [Check your run](#checks) · [Troubleshooting](#help)

<a id="data"></a>
## From the workbook to customer profiles

| Stage | Records | What changed |
|---|---:|---|
| Original workbook | 1,067,371 | Combined two yearly sheets |
| UK rows with a customer ID | 741,301 | Kept purchases linked to an identifiable UK customer |
| Positive quantities | 725,296 | Removed 16,005 rows with zero or negative quantities |
| Positive prices | 725,250 | Removed another 46 rows with zero or negative prices |
| Customer profiles | 5,350 | Grouped the remaining sales by customer ID |

A single invoice can include several products. I counted **distinct invoices** for order frequency and used every eligible product line to calculate spend.

### What each column means

The workbook uses slightly different names from the notebook. I renamed three columns so the same names appear in the cleaning, RFM and prediction steps.

| Workbook field | Notebook field | How I used it |
|---|---|---|
| Invoice | `InvoiceNo` | Count distinct orders for each customer |
| StockCode | `StockCode` | Identify the product on an invoice line |
| Description | `Description` | Read the product name when inspecting rows |
| Quantity | `Quantity` | Exclude non-positive quantities and calculate line value |
| InvoiceDate | `InvoiceDate` | Find the most recent purchase and count monthly activity |
| Price | `UnitPrice` | Exclude non-positive prices and calculate sales in pounds |
| Customer ID | `CustomerID` | Link purchase lines to the same customer |
| Country | `Country` | Select United Kingdom transactions |

Only the three RFM values enter the clustering algorithms. Customer IDs connect the results back to customers. Customers with nearby ID numbers have no reason to shop alike.

### Why the row count changes

The workbook starts with one row per invoice line. A customer buying four different products in one order can contribute four rows, one invoice and one customer profile. That distinction matters when reading a chart labelled “transactions”.

For example, the monthly activity chart counts lines across all countries before filtering. The segment analysis uses UK customers with known IDs and positive sales. An increase in monthly rows could come from more orders or from more items per order. To distinguish the two, I would compare distinct invoice counts and lines per invoice.

### See how pandas combines the two Excel sheets

Run this example from the project root.

```python
import pandas as pd

file = "data/online_retail_II.xlsx"
df1 = pd.read_excel(file, sheet_name=0)
df2 = pd.read_excel(file, sheet_name=1)
df = pd.concat([df1, df2], ignore_index=True)

print(df.shape)
```

The first sheet has 525,461 rows and the second has 541,910. The combined shape is `(1067371, 8)`.


### Work through one example by hand

Suppose a customer bought the following items in December 2011.

| Date | Invoice | Quantity | Unit price | Line total |
|---|---|---:|---:|---:|
| 1 Dec | A | 2 | £10 | £20 |
| 1 Dec | A | 1 | £15 | £15 |
| 8 Dec | B | 3 | £5 | £15 |

Using 31 December as the reference date, the last order was **23 days** earlier. The three lines belong to **two orders**, and the customer spent **£50**. The resulting RFM row is `(23, 2, 50)`.


<a id="statistics"></a>
## What the purchase history shows

The median customer spent **£849.91** across the observation period. Average spending was **£2,751.99**, more than three times the median. A small group of very large buyers pulled the average upward.

| Customer measure | Median | Mean | Maximum |
|---|---:|---:|---:|
| Days since last purchase | 119 | 223.55 | 759 |
| Unique orders | 3 | 6.27 | 336 |
| Total spending | £849.91 | £2,751.99 | £608,821.65 |

These figures come from the original customer profiles, before capping and scaling. Each column describes a separate statistic. The customer with the most orders may be different from the customer with the highest spend.

### How many customers generated 80% of sales?

I sorted customers by total spending, starting with the largest buyer. Then I calculated the running share of sales and found the first row where it reached 80%.

```python
spend = rfm_df["Monetary"].sort_values(ascending=False)
share = spend.cumsum() / spend.sum()
count = (share < 0.80).sum() + 1

print(count)
print(round(100 * count / len(spend), 2))
```

The first 1,301 customers accounted for at least 80% of sales. That works out to 24.32% of the customer base. The familiar 80/20 rule describes the general pattern, although the exact share here is closer to one in four.

This calculation ranks customers by spend alone. K-Means uses all three features, so this list can include customers outside the Champions segment.


### Why cap large values before clustering?

The middle half of customers placed between one and seven orders. At the upper end, one customer placed 336. That difference can strongly influence a distance calculation.

For order frequency, the first quartile was 1 and the third quartile was 7. The interquartile range was therefore 6. Using the notebook’s rule, the upper limit was **7 + 3 × 6 = 25 orders**.

| Processing stage | Example for a customer with 336 orders |
|---|---|
| Original profile | Keep 336 for reporting. |
| Capping | Use 25 as the input to the next step. |
| Log transformation | Calculate `log1p(25)`, approximately 3.26. |
| Scaling | Centre and scale this value using the training data. |

One trade-off is that 30 and 336 orders now have the same frequency input. Recency and spending can still separate those customers. This is why I kept a copy of the original features for business reporting.


### How much did preprocessing change the data?

I recalculated the limits from the cleaned profiles. The notebook caps only the high end of each feature. A customer can exceed more than one limit, so the last column counts affected values separately.

| Feature | Upper limit | Profiles above the limit |
|---|---:|---:|
| Recency | 1,470 days | 0 |
| Frequency | 25 orders | 189 |
| Monetary | £7,851.12 | 327 |

Recency had a maximum of 759 days. Its limit therefore left every value unchanged. For spending, the difference was substantial. Even the largest buyer entered the log transformation at around £7,851, while their full purchase history stayed available in the report.

| Feature | Original skewness | Skewness after capping and log transformation |
|---|---:|---:|
| Frequency | 10.43 | 0.64 |
| Monetary | 28.97 | −0.14 |

Skewness describes how far a distribution stretches to one side. The very large positive values in the first column reflect a few customers with unusually many orders or very high spending. The transformed spending distribution is much closer to symmetric.

<details>
<summary><b>Reproduce the capping check after cell 20</b></summary>

```python
for col in ["Recency", "Frequency", "Monetary"]:
    limit = limits[col]
    affected = (rfm_df[col] > limit).sum()
    print(col, round(limit, 2), affected)

print(rfm[["Frequency_log", "Monetary_log"]].skew().round(2))
```

The original `rfm_df` gives the count above each limit. The working copy `rfm` contains the transformed values used for scaling.

</details>

[Back to top](#top)

<a id="segments"></a>
## Customer segments

I set K-Means to form four groups and named them using their average purchase patterns. The clearest difference between the two least frequent groups was **time since the last purchase**. Both averaged about 1.6 orders, but Hibernating customers had been away for almost 390 days longer.

| Segment | Customers | Days since purchase | Orders | Spend | Offer to test |
|---|---:|---:|---:|---:|---|
| Champions | 1,109 | 65 | 19.26 | £9,740.96 | Early access to new products |
| Loyal Customers | 1,684 | 140 | 4.77 | £1,694.58 | Bundles based on past orders |
| Occasional Customers | 1,138 | 131 | 1.64 | £362.88 | Suggestions for a second purchase |
| Hibernating | 1,419 | 521 | 1.61 | £460.75 | A limited-time return offer |

Days, orders and spend are group averages in the original units. Spend includes positive sales only. The offers are ideas for future tests.

### How I calculated the three RFM features

| Feature | Calculation | Interpretation |
|---|---|---|
| Recency | Days between the latest purchase and 31 December 2011 | A smaller number means a more recent purchase. |
| Frequency | Number of distinct invoices | An order with several products counts once. |
| Monetary | Sum of quantity × unit price | Total purchase value across eligible orders. |

For the model, the three features need comparable scales. A difference of £100 in spending could otherwise dominate a difference of two orders.

For clustering, I capped each feature at Q3 + 3 × IQR, applied `log1p` to frequency and monetary value, then used `StandardScaler` on all three features. I kept the original values for the segment table above.


### Two comparisons that explain the segments

**Champions and Loyal Customers** both placed repeat orders. Champions averaged about four times as many orders and spent about 5.7 times as much. I would test early access with Champions and complementary products with Loyal Customers.

**Occasional and Hibernating customers** placed nearly the same number of orders. The Hibernating group actually spent more on average, yet its last purchase was much further in the past. A ranking based only on spending would miss that difference.

<details>
<summary><b>Which segment is the largest?</b></summary>

| Segment | Share of customers | Customers |
|---|---:|---:|
| Loyal Customers | 31.48% | 1,684 |
| Hibernating | 26.52% | 1,419 |
| Occasional Customers | 21.27% | 1,138 |
| Champions | 20.73% | 1,109 |

Loyal Customers form the largest group. Champions are the smallest by headcount and have the highest average spending. The percentages in this table measure customer count, not revenue share.

</details>

<a id="sales"></a>
## Sales by customer segment

I calculated these additional figures from the original positive purchase amounts and the saved four-cluster model. The amounts are in pounds, before subtracting returns. The final column divides each segment’s total sales by its total number of invoices.

| Segment | Customer share | Sales share | Sales per invoice |
|---|---:|---:|---:|
| Champions | 20.73% | 73.37% | £505.79 |
| Loyal Customers | 31.48% | 19.38% | £354.89 |
| Hibernating | 26.52% | 4.44% | £286.76 |
| Occasional Customers | 21.27% | 2.80% | £221.78 |

Champions placed more orders per person and spent more per invoice. Together, those two effects explain why a group of 1,109 customers contributed about £10.80 million in positive sales. Percentages may differ slightly from 100% due to rounding.

### Are the biggest spenders all Champions?

The top 1,301 spenders generated 80% of sales. I checked which of the four groups those buyers belonged to.

| Segment | Customers in the top 1,301 | All customers in the segment |
|---|---:|---:|
| Champions | 1,030 | 1,109 |
| Loyal Customers | 256 | 1,684 |
| Hibernating | 15 | 1,419 |
| Occasional Customers | 0 | 1,138 |

**271 of the top spenders fell outside Champions.** Fifteen were in the Hibernating segment. A customer can spend heavily during one period and then go quiet for months. Those 15 profiles are worth reviewing before sending a general reactivation offer.

<details>
<summary><b>Calculate both shares in the notebook</b></summary>

Run this after the cell that assigns `Persona`. It uses the original RFM values so the caps applied during model training do not reduce reported sales.

```python
groups = rfm_df.groupby("Persona")
sales = groups["Monetary"].sum()
orders = groups["Frequency"].sum()

summary = pd.DataFrame()
summary["Customer share (%)"] = groups.size() / len(rfm_df) * 100
summary["Sales share (%)"] = sales / sales.sum() * 100
summary["Sales per invoice"] = sales / orders
display(summary.round(2))

top_buyers = rfm_df.nlargest(1301, "Monetary")
print(top_buyers["Persona"].value_counts())
```

The last command lists groups with at least one member in the selection. A group with zero customers will be absent from that output.

</details>

### What does a typical customer look like?

Averages help estimate overall demand, while the median describes the middle buyer. The difference is especially visible among Champions, whose mean spend was £9,740.96 and whose median was £4,951.15.

| Segment | Median days since purchase | Median orders | Median spend |
|---|---:|---:|---:|
| Champions | 40 | 13 | £4,951.15 |
| Loyal Customers | 86 | 5 | £1,309.64 |
| Occasional Customers | 95 | 1 | £331.29 |
| Hibernating | 492 | 1 | £316.25 |

The typical Hibernating and Occasional buyers each placed one order and spent a similar amount. Their median purchase dates were **397 days apart**. This is the strongest reason to give them different follow-up messages.

### First purchases and repeat purchases

Across the observed period, 1,474 customers placed one qualifying order. The remaining 3,876 placed at least two. The table below shows why the timing of a first purchase matters.

| Segment | Customers with one order | Customers with repeat orders |
|---|---:|---:|
| Champions | 0 | 1,109 |
| Loyal Customers | 12 | 1,672 |
| Occasional Customers | 587 | 551 |
| Hibernating | 875 | 544 |

Twelve customers in the Loyal group placed just one order. The cluster name describes the group average, so I would check each customer’s actual order count before sending a message thanking them for repeat purchases.

The workbook ends on 9 December 2011. Someone who purchased for the first time that week had little opportunity to return before the data ended. A fair follow-up study would give each new customer the same observation window.

### How I would test the offers

| Segment | Question | What to measure |
|---|---|---|
| Champions | Does early access encourage another purchase? | Repeat purchase rate within 30 days |
| Loyal Customers | Do bundles increase basket size? | Average order value |
| Occasional Customers | Do recommendations bring buyers back? | Share who order again within 60 days |
| Hibernating | Does a reminder restart purchasing? | Share who return within 30 days |

For each segment, I would randomly split customers into two groups. One group would receive the offer and the other would receive the usual communication. Comparing their results would help estimate the effect of the campaign. These tests have yet to be run.

<a id="results"></a>
## Model comparison

| Final model | Groups | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Noise |
|---|---:|---:|---:|---:|---:|
| **K-Means** | 4 | **0.3735** | 0.9054 | **5,796.97** | 0% |
| Agglomerative · Ward | 4 | 0.3708 | **0.8786** | 4,867.13 | 0% |
| DBSCAN | 2 | 0.3335 | 1.0272 | 3,121.37 | 0.49% |

Arrows show which direction is better. DBSCAN excluded 26 noise points from its scores, so its evaluation covers a slightly different set of customers.

### How to read the three scores

- **Silhouette** compares how closely each customer fits their own cluster with how closely they fit the nearest alternative. Higher values indicate clearer separation.
- **Davies–Bouldin** compares the spread within clusters with the distance between them. Lower values are better.
- **Calinski–Harabasz** measures how much variation lies between groups relative to the variation within them. Higher values are better.

K-Means leads Ward by only 0.0027 on silhouette. The two scores are close enough that I also considered how easily I could explain the groups and assign future customers.


**I chose K-Means** because its four groups suggest distinct campaigns and the trained model can assign new customers to a group. Ward was close on silhouette and had the best Davies–Bouldin score.

<details>
<summary><b>Why choose four clusters when two scored higher?</b></summary>

I tested K-Means with 2 through 10 clusters. Two groups gave the highest silhouette score. Four groups gave the marketing team a useful distinction between occasional buyers and customers who had been inactive for a long time. With four groups, the silhouette score ranged from 0.37347 to 0.37357 across five random seeds.

</details>

<details>
<summary><b>How closely did the models agree?</b></summary>

Ward grouped 1,108 of the 1,109 K-Means Champions together. The biggest split was among Loyal Customers, who appeared across all four Ward groups.

DBSCAN worked best in the tested grid at `eps=0.5` and `min_samples=5`. Some unusual customers had very high spending, so the marketing team should review noise points separately.

</details>

### What each algorithm does with the same customer

**K-Means** starts with a chosen number of centres. Each customer joins the nearest centre, then the model recalculates each centre from its members. It repeats those steps until the groups settle or the iteration limit is reached. The saved centres make it possible to score another profile later.

**Agglomerative clustering** starts with individual customers and merges groups. Ward linkage chooses the merge that adds the least variation within groups. The dendrogram records the order and distance of those merges. Cutting the tree at different heights gives different numbers of groups.

**DBSCAN** uses local density. A customer in a crowded part of the feature space can connect to nearby customers. A customer outside the dense regions may receive the label `-1`. The result depends on the neighbourhood radius and the minimum number of nearby samples.

### How stable was the selected model?

I ran four-cluster K-Means with five random seeds and ten initializations per run. The final selected model used twenty initializations.

| Random seed | Silhouette |
|---:|---:|
| 0 | 0.37353 |
| 7 | 0.37351 |
| 21 | 0.37347 |
| 42 | 0.37353 |
| 99 | 0.37357 |

The spread was about 0.00010. Rounding the standard deviation to four decimal places displays zero in the notebook. The scores above show the small differences that rounding hides.

### Compare the settings I tested

| Method | Settings tested | Selected configuration |
|---|---|---|
| K-Means | 2 to 10 clusters | 4 clusters, 20 initializations, 500 maximum iterations |
| Agglomerative | Ward, complete and average linkage | 4 clusters with Ward linkage |
| DBSCAN | 5 epsilon values × 4 minimum sample counts | Epsilon 0.5 and 5 minimum samples |

Ward scored 0.3708 on silhouette, followed by average linkage at 0.3639 and complete linkage at 0.3075. The dendrogram cut at about 39.04 produced four groups.

For DBSCAN, I calculated silhouette only when at least two clusters remained after excluding noise. Blank heatmap cells indicate configurations without a valid score.


<a id="agreement"></a>
## Where the models disagree

The comparison table above scores each model as a whole. Looking at individual customer assignments answers another question. Would two different methods send the same people into the same campaign?

### Compare K-Means and Ward customer by customer

Each row shows one K-Means segment. Each column shows the Ward group those same people joined. The names across the top describe the average purchase behaviour in each Ward group.

| K-Means segment | Regular buyers | Champions | Hibernating | At-risk repeat buyers | Total |
|---|---:|---:|---:|---:|---:|
| Champions | 1 | 1,108 | 0 | 0 | 1,109 |
| Loyal Customers | 1,092 | 380 | 1 | 211 | 1,684 |
| Occasional Customers | 984 | 0 | 154 | 0 | 1,138 |
| Hibernating | 33 | 0 | 1,141 | 245 | 1,419 |
| **Total** | **2,110** | **1,488** | **1,296** | **456** | **5,350** |

Ward identified 456 at-risk repeat buyers. On average, they placed about four orders but had gone 455 days without purchasing. K-Means split them between Loyal Customers and Hibernating customers. I would review this group before deciding who receives a win-back campaign.

The model IDs have no shared meaning. For example, K-Means assigned Champions to cluster 0 while Ward used cluster 1 for its highest-spending group.


### What did DBSCAN find among the 26 unusual customers?

DBSCAN grouped many customers into repeat buyers and one-time buyers. Another 26 customers fell outside its dense groups.

| Measure | Repeat buyers | One-time buyers | Noise |
|---|---:|---:|---:|
| Average days since purchase | 163.05 | 378.87 | 450.04 |
| Average orders | 8.28 | 1.00 | 4.96 |
| Average spend | £3,612.21 | £302.38 | £13,102.40 |

Among noise points, the median spend was only £528.88, while the maximum was £168,472.50. The average hides a wide range of behaviour. I would check the largest invoices and the purchase dates before deciding how to contact these customers.


<details>
<summary><b>How sensitive was DBSCAN to its settings?</b></summary>

The table shows silhouette scores for the eight combinations that produced a valid score. Higher scores indicate greater separation among the customers assigned to clusters.

| Epsilon | 3 minimum samples | 5 minimum samples | 8 minimum samples | 10 minimum samples |
|---|---:|---:|---:|---:|
| 0.3 | 0.005152 | 0.105491 | 0.198689 | 0.201054 |
| 0.5 | 0.304084 | **0.333463** | 0.333440 | 0.333265 |

At epsilon 0.5, the scores for 5 and 8 minimum samples were almost identical. I chose 5 because it gave the highest valid score in this grid. I would compare noise rates and customer assignments before treating that small difference as meaningful.

The other tested epsilon values were 0.7, 1.0 and 1.5. None of those combinations produced a valid silhouette score after noise removal.

</details>

[Back to top](#top)

<a id="charts"></a>
## Explore the charts

[![Monthly transaction rows from December 2009 to December 2011](screenshots/06_01_monthly_transactions.png)](screenshots/06_01_monthly_transactions.png)

Transaction counts peaked in November in both years. December 2011 covers only part of the month, which helps explain the sharp drop at the end.

### RFM distributions after preprocessing

**Recency, log frequency and log monetary value**

[![Recency, log frequency and log monetary value](screenshots/19_01_histograms_after_log.png)](screenshots/19_01_histograms_after_log.png)


### K-Means · choosing k and viewing the segments

**Elbow curve**

[![Elbow curve](screenshots/22_01_elbow_curve.png)](screenshots/22_01_elbow_curve.png)

**Silhouette by cluster count**

[![Silhouette by cluster count](screenshots/23_01_silhouette_curve.png)](screenshots/23_01_silhouette_curve.png)

**K-Means customer groups in 3D**

[![K-Means customer groups in 3D](screenshots/27_01_clusters_3d.png)](screenshots/27_01_clusters_3d.png)


### Hierarchical clustering · finding the cut

**Ward dendrogram with the four-group cut**

[![Ward dendrogram with the four-group cut](screenshots/30_01_dendrogram.png)](screenshots/30_01_dendrogram.png)

**Ward customer groups in 3D**

[![Ward customer groups in 3D](screenshots/34_01_clusters_3d.png)](screenshots/34_01_clusters_3d.png)


### DBSCAN · tuning and noise detection

**Sorted neighbour distances**

[![Sorted neighbour distances](screenshots/36_01_knn_distance_plot.png)](screenshots/36_01_knn_distance_plot.png)

**Silhouette scores across the parameter grid**

[![Silhouette scores across the parameter grid](screenshots/39_02_parameter_heatmap.png)](screenshots/39_02_parameter_heatmap.png)

**DBSCAN clusters with noise in grey**

[![DBSCAN clusters with noise in grey](screenshots/42_01_clusters_3d.png)](screenshots/42_01_clusters_3d.png)


[Browse all 10 chart files](screenshots/)

### Reading the charts together

| If you want to understand… | Start with | Then compare |
|---|---|---|
| Why the chosen number of groups matters | Elbow curve | Silhouette by cluster count |
| How a hierarchy becomes four groups | Ward dendrogram | Ward 3D scatter plot |
| How a radius affects density | Sorted neighbour distances | DBSCAN heatmap |
| Which customers look unusual | Grey points in the DBSCAN plot | The spending distribution of noise points |

In the 3D views, each point represents one customer. Frequency and spending use log-transformed axes so smaller values remain visible. The model also uses capping and standardization. Visual distances in a projected view can therefore differ from the distances the model used. The colour numbers are local to each algorithm.

[Back to top](#top)

<a id="run"></a>
## Run locally

Extract the project ZIP and open a terminal in the folder containing [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open [the notebook](notebooks/CustomerSegmentation_UnsupervisedLearning.ipynb) and select **Run All**. It reads both sheets directly from [the Excel workbook](data/online_retail_II.xlsx). The final cells save the model, scaler, outlier limits and persona names in [models](models/).

### Find the saved files and understand what each one does

| File | Purpose |
|---|---|
| [Excel workbook](data/online_retail_II.xlsx) | Source transactions for both periods |
| [Jupyter notebook](notebooks/CustomerSegmentation_UnsupervisedLearning.ipynb) | Data cleaning, charts, clustering and test predictions |
| [Scaler](models/rfm_scaler.pkl) | Applies the scaling learned from the training data |
| [K-Means model](models/customer_segmentation_model.pkl) | Assigns a scaled customer profile to a cluster |
| [RFM details](models/rfm_details.pkl) | Stores the upper limits and the mapping from cluster IDs to names |
| [Summary report](reports/summary_report.md) | Explains the results and suggested campaigns |

The project pins scikit-learn to version 1.8.0. Running the notebook regenerates the three model files together.


<a id="predict"></a>
## Try a prediction

Run this example after the notebook defines `predict_segment()`. The customer last purchased 450 days ago, placed one order and spent £250.

```python
predict_segment(450, 1, 250)
```

<details>
<summary><b>Reveal the result and compare other examples</b></summary>

The saved run returns `(2, 'Hibernating')`. The long gap since the last order helps explain this result.

| Days | Orders | Spend | Predicted segment |
|---:|---:|---:|---|
| 20 | 35 | £15,000 | Champions |
| 30 | 5 | £1,200 | Loyal Customers |
| 120 | 2 | £500 | Occasional Customers |
| 450 | 1 | £250 | Hibernating |

Cluster numbers can change after retraining. Use the persona mapping from the same run.

</details>

### Trace a prediction from input to output

For a new customer, the prediction function applies the saved caps, transforms frequency and spending with `log1p`, and uses the fitted scaler. K-Means then finds the nearest cluster centre. The stored mapping converts its numeric label into a persona.

<details>
<summary><b>Try changing only the time since the last purchase</b></summary>

Run this after the prediction function is defined. Hold the order count and spending constant so that only recency changes.

```python
for days in [30, 120, 240, 450]:
    cluster, persona = predict_segment(days, 2, 500)
    print(days, persona)
```

Compare the printed names. If the name changes between two rows, try a value between those two dates to narrow down where the change occurs. That boundary applies to this particular combination of orders and spending. Customers with other purchase histories may switch groups at a different point.

</details>

<a id="experiment"></a>
## A small prediction experiment

I ran the saved model for a buyer with **two orders and £500 in total purchases**. I kept both values fixed and varied the days since the last purchase.

| Days since purchase | Model output | Interpretation |
|---:|---|---|
| 30 | Occasional Customers | A recent buyer with few orders |
| 120 | Occasional Customers | The profile remains in the same group |
| 240 | Occasional Customers | The gap has grown, but the nearest centre is unchanged |
| 450 | Hibernating | The nearest centre now belongs to the inactive group |

For this profile, the label changed somewhere between 240 and 450 days. The experiment does not establish a universal inactivity threshold. A frequent buyer with a larger purchase history can follow a different pattern.

### What happens inside the prediction function?

| Step | Example input or operation | Why it matters |
|---|---|---|
| Receive a profile | 450 days, 2 orders, £500 | Use the same units as the training data |
| Apply the saved limits | All three inputs are within the limits | Keep extreme inputs consistent with training |
| Transform two features | `log1p(2)` and `log1p(500)` | Match the feature transformations used for training |
| Scale the row | Call the fitted scaler’s `transform` method | Reuse the original means and standard deviations |
| Find the closest centre | Call the trained model’s `predict` method | Select a cluster from the existing four |
| Retrieve the group name | Look up the cluster ID in the saved mapping | Return a readable result alongside the ID |

The function expects an existing buyer with a recorded purchase history. For someone who has never placed an order, the date of the last purchase is undefined. I would handle those visitors separately until they make their first purchase.

<a id="checks"></a>
## Check your notebook run

After running the notebook, compare the following checkpoints with the saved results. They help identify which stage to inspect if a number looks different.

| Checkpoint | Expected value |
|---|---|
| Combined Excel data | 1,067,371 rows and 8 columns |
| Cleaned transaction data | 725,250 rows |
| Unique UK customers | 5,350 |
| Scaled features | 5,350 rows and 3 columns |
| K-Means and Ward | 4 groups each |
| DBSCAN | 2 groups and 26 noise points |

<details>
<summary><b>Run a quick validation cell</b></summary>

This optional cell checks the saved dataset and settings used in this project. A failed assertion identifies a difference worth investigating.

```python
assert len(df) == 725250
assert rfm_df["CustomerID"].is_unique
assert rfm_scaled.shape == (5350, 3)
assert np.isfinite(rfm_scaled).all()
assert rfm_df["KMeans_Cluster"].nunique() == 4
assert rfm_df["Agg_Cluster"].nunique() == 4
assert (rfm_df["DBSCAN_Cluster"] == -1).sum() == 26

print("All checks passed")
```

</details>

<a id="help"></a>
## Troubleshooting

<details>
<summary><b>The notebook cannot find the workbook</b></summary>

Keep the Excel file in `data/online_retail_II.xlsx`. The notebook looks for the data folder in the current working directory and then in its parent. Open Jupyter from the project root or the notebooks folder.

```python
from pathlib import Path

print(Path.cwd())
print(Path("data/online_retail_II.xlsx").exists())
print(Path("../data/online_retail_II.xlsx").exists())
```

At least one of the two file checks should print `True`.

</details>

<details>
<summary><b>Only about half the expected rows loaded</b></summary>

The workbook contains two sheets. Check that both `sheet_name=0` and `sheet_name=1` were read, then combine them with `pd.concat`. Check the shape immediately after combining the sheets, before filtering by country.

</details>

<details>
<summary><b>A library is missing or the prediction function is undefined</b></summary>

Install the packages from the project root using `python -m pip install -r requirements.txt`. Select the matching Python environment in Jupyter and restart the kernel. Run the notebook from the first cell so the scaler, cluster model and persona mapping are in memory before testing predictions.

</details>

<details>
<summary><b>My cluster numbers changed after retraining</b></summary>

Check the group averages and customer counts first. Cluster labels are arbitrary IDs. Keep the scaler, model and persona mapping from the same training run together so the displayed names match the current clusters.

</details>

## Limitations and next steps

- **Returns and cancellations.** The monetary feature measures positive sales. A future version could compare gross spending with spending after returns.
- **Seasonality.** A customer who buys gifts every November may look inactive for most of the year. I would check whether the same pattern repeats across years.
- **Customer history.** A recent first-time buyer has had little time to place another order. Customer tenure could help separate new buyers from long-term occasional buyers.
- **Model stability.** Similar silhouette scores across five runs show consistent overall separation. To check individual assignments, I would also compare cluster membership across runs.

## Data quality and reproducibility

The workbook covers 1 December 2009 through 9 December 2011. I used the project’s fixed reference date of 31 December 2011. Even the latest purchases therefore have a positive recency value. For a new dataset, the analysis date should be documented alongside the reporting period.

A separate duplicate check found **24,862 exact repeat rows** among the 725,250 cleaned sales lines using pandas’ default duplicate count. The original analysis retains them. Matching lines may reflect repeated products or overlap between the two sheets. The workbook needs further review before deciding which entries to remove.

This matters most for spending. Repeating an identical line adds its value again, while the distinct invoice count stays the same. I would compare the original and deduplicated versions before using these sales totals for a business decision.

<details>
<summary><b>Inspect repeated rows without modifying the data</b></summary>

Run this after the cleaning step. The preview includes the first occurrence in each matching group so you can inspect the complete set of matching rows.

```python
print("Repeated rows after the first occurrence", df.duplicated().sum())

matches = df[df.duplicated(keep=False)]
display(matches.sort_values(["InvoiceNo", "StockCode"]).head(10))
```

The first count and the preview use different settings by design. The count measures additional copies. The preview also includes the first copy.

</details>

### What I would check before another run

- Confirm the time period covered by each sheet and investigate overlapping invoices.
- Choose a reference date that matches the reporting period.
- Compare gross sales with a version that includes refunds and cancellations.
- Recalculate customer profiles using the same observation window for each group.
- Check whether the proposed offers improve repeat purchases in a controlled test.

[Back to top](#top)

## Video walkthrough

<!-- Replace the next line with the video link after recording. -->
The recording is pending. The [summary report](reports/summary_report.md) covers the main findings.

---

**[Prince Vaghasiya](https://github.com/PrinceV68)** · Unsupervised Machine Learning &nbsp; · &nbsp; [Back to top](#top)
