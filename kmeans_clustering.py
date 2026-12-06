import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def load_data():
    data = pd.read_csv("customer_data.csv")

    required_columns = [
        "Annual_Income",
        "Spending_Score",
        "Purchase_Frequency"
    ]

    if data.empty:
        raise ValueError("Dataset is empty.")

    if not all(column in data.columns for column in required_columns):
        raise ValueError("Required columns are missing.")

    if data[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not data[required_columns].apply(
        lambda column: pd.api.types.is_numeric_dtype(column)
    ).all():
        raise ValueError("Clustering columns must be numeric.")

    return data


def perform_clustering(data):
    features = data[
        ["Annual_Income", "Spending_Score", "Purchase_Frequency"]
    ]

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(features)

    silhouette_scores = {}

    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_data)

        score = silhouette_score(scaled_data, labels)
        silhouette_scores[k] = score

    best_k = max(silhouette_scores, key=silhouette_scores.get)

    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    data["Cluster"] = final_model.fit_predict(scaled_data)

    return data, silhouette_scores, best_k


def create_plots(data, scores):
    plt.figure(figsize=(8, 5))
    plt.plot(list(scores.keys()), list(scores.values()), marker="o")
    plt.title("Silhouette Score for Optimal Clusters")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(list(scores.keys()))
    plt.grid(True)
    plt.savefig("silhouette_plot.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        data["Annual_Income"],
        data["Spending_Score"],
        c=data["Cluster"],
        cmap="viridis",
        s=80
    )
    plt.title("Customer Segmentation using K-Means")
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")
    plt.savefig("customer_clusters.png")
    plt.close()


def main():
    data = load_data()

    clustered_data, scores, best_k = perform_clustering(data)

    print("\nSilhouette Scores:")
    for k, score in scores.items():
        print(f"K = {k}: {score:.4f}")

    print(f"\nOptimal Number of Clusters: {best_k}")
    print("\nCustomer Cluster Details:")
    print(clustered_data.to_string(index=False))

    clustered_data.to_csv("clustered_customers.csv", index=False)

    create_plots(clustered_data, scores)

    print("\nClustering completed successfully!")
    print("Plots and clustered dataset saved.")


if __name__ == "__main__":
    main()