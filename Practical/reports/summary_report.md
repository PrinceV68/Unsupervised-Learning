# Customer Segmentation — Summary Report

## Business problem and dataset

The marketing team wants to replace the same promotional messages sent to all customers with more relevant campaigns. This project uses the Online Retail II dataset from the UCI Machine Learning Repository. It contains 1,067,371 transaction rows across two Excel sheets, covering 2009–2011. I filtered the data to United Kingdom customers and removed missing customer IDs, non-positive quantities and non-positive unit prices. The cleaned data has 725,250 transaction rows and 5,350 unique customers. About 24.32% of customers contribute 80% of revenue, showing that a relatively small customer group drives most sales.

## RFM and preprocessing

Recency measures the days since each customer's latest purchase using 31 December 2011 as the reference date. Frequency counts unique invoices, and Monetary is the sum of Quantity multiplied by UnitPrice. I capped high outliers using Q3 + three times the interquartile range rather than deleting customers. Frequency and Monetary were log-transformed to reduce skewness. StandardScaler was used on Recency and the two transformed features because all three clustering algorithms depend on distances. Original-scale RFM values were retained for business interpretation.

## Model results

I tested K-Means for k=2 through 10 and chose four clusters for practical marketing detail, even though two clusters had the highest silhouette. The final K-Means silhouette was 0.3735, Davies-Bouldin was 0.9054 and Calinski-Harabasz was 5796.9654. Ward linkage performed best among the three hierarchical linkages tested, giving a silhouette of 0.3708 and Davies-Bouldin of 0.8786. The best tested DBSCAN parameters were epsilon 0.5 and min_samples 5. It found two clusters and 26 noise customers, with a non-noise silhouette of 0.3335. K-Means ranked first by silhouette and Calinski-Harabasz, while Ward ranked first by Davies-Bouldin. The five K-Means stability scores were nearly identical. K-Means is recommended because its four groups are useful and it can score new customers.

## Customer segments

- **Champions:** Recent, frequent, high-spending customers. Offer loyalty rewards and early product access.
- **Loyal Customers:** Repeat customers with intermediate spending. Recommend personalised bundles and related products.
- **Hibernating:** Customers with a long gap since their last purchase. Test a limited-time win-back offer.
- **Occasional Customers:** Low-frequency, lower-spending customers. Encourage product discovery and repeat purchases.

## Next steps

The next iteration could include product categories, average basket value, returns, discount usage, customer tenure and campaign engagement. Marketing feedback could help refine the segments with semi-supervised methods. A real-time scoring API could use the saved outlier limits, scaler, model and persona mapping. Campaign effectiveness should be tested using control groups, and cluster profiles should be monitored as customer behaviour changes.
