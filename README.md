# K-Means Customer Clustering

## Project Description
This project uses the K-Means clustering algorithm to segment customers into different groups based on their annual income, spending score, and purchase frequency.

## Objective
To identify customer groups and determine the optimal number of clusters using the Silhouette Score.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Pytest

## Project Workflow
1. Load customer data from a CSV file.
2. Validate the input data.
3. Scale numerical features using StandardScaler.
4. Apply K-Means clustering for different values of K.
5. Calculate Silhouette Scores.
6. Select the optimal number of clusters.
7. Generate customer cluster and silhouette plots.
8. Save the clustered customer dataset.

## Design Choices
- **StandardScaler:** Used to bring numerical features to a comparable scale.
- **K-Means:** Selected because it is a simple and effective clustering algorithm for customer segmentation.
- **Silhouette Score:** Used to compare cluster quality and select the best K value.
- **Random State 42:** Used to make results reproducible.
- **Input Validation:** Checks required columns, missing values, and numeric data.
- **Automated Testing:** Pytest verifies dataset loading, required columns, clustering, and silhouette scores.

## Output Files
- `clustered_customers.csv`
- `silhouette_plot.png`
- `customer_clusters.png`

## How to Run
```bash
python kmeans_clustering.py