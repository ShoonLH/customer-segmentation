# -*- coding: utf-8 -*-

"""
Mall Customer Segmentation and
Personalized Marketing Recommendation System

Machine Learning Algorithm:
K-Means Clustering
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n==============================================")
print("       MALL CUSTOMER SEGMENTATION SYSTEM")
print("==============================================\n")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Mall_Customers.csv"
RESULT_PATH = PROJECT_ROOT / "results" / "Mall_Customer_Segmentation_Results.csv"

customer_dataset = pd.read_csv(DATA_PATH)

print("First 5 rows of dataset:")
print(customer_dataset.head())


# ============================================================
# 3. BASIC DATA INFORMATION
# ============================================================

print("\n==============================================")
print("DATASET SHAPE")
print("==============================================")

print(customer_dataset.shape)


print("\n==============================================")
print("STATISTICAL DESCRIPTION")
print("==============================================")

print(customer_dataset.describe())


print("\n==============================================")
print("DATA TYPES")
print("==============================================")

print(customer_dataset.dtypes)


print("\n==============================================")
print("DATA INFORMATION")
print("==============================================")

customer_dataset.info()


# ============================================================
# 4. CHECK MISSING VALUES
# ============================================================

print("\n==============================================")
print("MISSING VALUES")
print("==============================================")

print(customer_dataset.isnull().sum())


# ============================================================
# 5. REMOVE CUSTOMER ID
# ============================================================

# CustomerID is only an identifier.
# It is not useful for clustering.

customer_dataset.drop(
    ["CustomerID"],
    axis=1,
    inplace=True
)

print("\nDataset after removing CustomerID:")
print(customer_dataset.head())


# ============================================================
# 6. BASIC VISUALIZATION
# ============================================================

# ------------------------------------------------------------
# 6.1 Distribution of Age, Income and Spending Score
# ------------------------------------------------------------

plt.figure(figsize=(15, 5))

features = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

for i, feature in enumerate(features, 1):

    plt.subplot(1, 3, i)

    sns.histplot(
        customer_dataset[feature],
        bins=20,
        kde=True
    )

    plt.title("Distribution of " + feature)
    plt.xlabel(feature)
    plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 6.2 Gender Distribution
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    x="Gender",
    data=customer_dataset,
    hue="Gender",
    legend=False
)

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()





# ============================================================
# 7. AGE GROUP ANALYSIS
# ============================================================

age_18_25 = customer_dataset[
    (customer_dataset["Age"] >= 18) &
    (customer_dataset["Age"] <= 25)
]

age_26_35 = customer_dataset[
    (customer_dataset["Age"] >= 26) &
    (customer_dataset["Age"] <= 35)
]

age_36_45 = customer_dataset[
    (customer_dataset["Age"] >= 36) &
    (customer_dataset["Age"] <= 45)
]

age_46_55 = customer_dataset[
    (customer_dataset["Age"] >= 46) &
    (customer_dataset["Age"] <= 55)
]

age_above_55 = customer_dataset[
    customer_dataset["Age"] >= 56
]

age_labels = [
    "18-25",
    "26-35",
    "36-45",
    "46-55",
    "55+"
]

age_counts = [
    len(age_18_25),
    len(age_26_35),
    len(age_36_45),
    len(age_46_55),
    len(age_above_55)
]

plt.figure(figsize=(10, 6))

sns.barplot(
    x=age_labels,
    y=age_counts,
    hue=age_labels,
    legend=False
)

plt.title("Number of Customers by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# ============================================================
# 8. INCOME VS SPENDING SCORE
# ============================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    data=customer_dataset,
    s=80
)

plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")

plt.tight_layout()
plt.show()


# ============================================================
# 9. SPENDING SCORE GROUP ANALYSIS
# ============================================================

ss_1_20 = customer_dataset[
    (customer_dataset["Spending Score (1-100)"] >= 1) &
    (customer_dataset["Spending Score (1-100)"] <= 20)
]

ss_21_40 = customer_dataset[
    (customer_dataset["Spending Score (1-100)"] >= 21) &
    (customer_dataset["Spending Score (1-100)"] <= 40)
]

ss_41_60 = customer_dataset[
    (customer_dataset["Spending Score (1-100)"] >= 41) &
    (customer_dataset["Spending Score (1-100)"] <= 60)
]

ss_61_80 = customer_dataset[
    (customer_dataset["Spending Score (1-100)"] >= 61) &
    (customer_dataset["Spending Score (1-100)"] <= 80)
]

ss_81_100 = customer_dataset[
    (customer_dataset["Spending Score (1-100)"] >= 81) &
    (customer_dataset["Spending Score (1-100)"] <= 100)
]

score_labels = [
    "1-20",
    "21-40",
    "41-60",
    "61-80",
    "81-100"
]

score_counts = [
    len(ss_1_20),
    len(ss_21_40),
    len(ss_41_60),
    len(ss_61_80),
    len(ss_81_100)
]

plt.figure(figsize=(10, 6))

sns.barplot(
    x=score_labels,
    y=score_counts,
    hue=score_labels,
    legend=False
)

plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# ============================================================
# 10. K-MEANS CLUSTERING
# AGE + SPENDING SCORE
# ============================================================

print("\n==============================================")
print("AGE + SPENDING SCORE CLUSTERING")
print("==============================================")

X1 = customer_dataset[
    ["Age", "Spending Score (1-100)"]
].values


# ------------------------------------------------------------
# Elbow Method
# ------------------------------------------------------------

wcss_1 = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X1)

    wcss_1.append(kmeans.inertia_)


plt.figure(figsize=(10, 6))

plt.plot(
    range(1, 11),
    wcss_1,
    marker="o"
)

plt.title("Elbow Method - Age and Spending Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid()

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Create 4 Clusters
# ------------------------------------------------------------

kmeans_1 = KMeans(
    n_clusters=4,
    init="k-means++",
    random_state=42,
    n_init=10
)

labels_1 = kmeans_1.fit_predict(X1)

print("\nAge + Spending Score Labels:")
print(labels_1)

print("\nCluster Centers:")
print(kmeans_1.cluster_centers_)


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    X1[:, 0],
    X1[:, 1],
    c=labels_1,
    cmap="rainbow",
    s=60
)

plt.scatter(
    kmeans_1.cluster_centers_[:, 0],
    kmeans_1.cluster_centers_[:, 1],
    color="black",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("Customer Clusters: Age vs Spending Score")
plt.xlabel("Age")
plt.ylabel("Spending Score (1-100)")
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 11. K-MEANS CLUSTERING
# INCOME + SPENDING SCORE
# ============================================================

print("\n==============================================")
print("INCOME + SPENDING SCORE CLUSTERING")
print("==============================================")

X2 = customer_dataset[
    ["Annual Income (k$)", "Spending Score (1-100)"]
].values


# ------------------------------------------------------------
# Elbow Method
# ------------------------------------------------------------

wcss_2 = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X2)

    wcss_2.append(kmeans.inertia_)


plt.figure(figsize=(10, 6))

plt.plot(
    range(1, 11),
    wcss_2,
    marker="o"
)

plt.title("Elbow Method - Income and Spending Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid()

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Create 5 Clusters
# ------------------------------------------------------------

kmeans_2 = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

labels_2 = kmeans_2.fit_predict(X2)

print("\nIncome + Spending Score Labels:")
print(labels_2)

print("\nCluster Centers:")
print(kmeans_2.cluster_centers_)


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    X2[:, 0],
    X2[:, 1],
    c=labels_2,
    cmap="rainbow",
    s=60
)

plt.scatter(
    kmeans_2.cluster_centers_[:, 0],
    kmeans_2.cluster_centers_[:, 1],
    color="black",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title(
    "Customer Clusters: Income vs Spending Score"
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 12. FINAL K-MEANS CLUSTERING
# AGE + INCOME + SPENDING SCORE
# ============================================================

print("\n==============================================")
print("FINAL CUSTOMER SEGMENTATION")
print("==============================================")

X3 = customer_dataset[
    [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
].values


# ------------------------------------------------------------
# Elbow Method
# ------------------------------------------------------------

wcss_3 = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X3)

    wcss_3.append(kmeans.inertia_)


plt.figure(figsize=(10, 6))

plt.plot(
    range(1, 11),
    wcss_3,
    marker="o"
)

plt.title("Elbow Method - Final Customer Segmentation")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid()

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Create Final 5 Clusters
# ------------------------------------------------------------

final_kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

final_labels = final_kmeans.fit_predict(X3)

customer_dataset["Cluster"] = final_labels


print("\nFinal Cluster Labels:")
print(final_labels)


print("\nFinal Cluster Centers:")
print(final_kmeans.cluster_centers_)


# ============================================================
# 13. FINAL 3D CLUSTER VISUALIZATION
# ============================================================

fig = plt.figure(figsize=(12, 9))

ax = fig.add_subplot(
    111,
    projection="3d"
)

scatter = ax.scatter(
    customer_dataset["Age"],
    customer_dataset["Annual Income (k$)"],
    customer_dataset["Spending Score (1-100)"],
    c=customer_dataset["Cluster"],
    cmap="rainbow",
    s=60
)

ax.set_title(
    "Final Customer Segmentation - 3D"
)

ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score (1-100)")

plt.tight_layout()
plt.show()


# ============================================================
# 14. CUSTOMER TYPE AND RECOMMENDATION
# ============================================================

recommendations = {

    0: {
        "Customer Type": "Low Income + Low Spending",
        "Recommendation":
            "Discounts, basic promotions and budget offers"
    },

    1: {
        "Customer Type": "Average Customers",
        "Recommendation":
            "Loyalty points, regular promotions and membership rewards"
    },

    2: {
        "Customer Type": "High-Value Customers",
        "Recommendation":
            "VIP rewards, premium offers and exclusive products"
    },

    3: {
        "Customer Type": "High Income + Low Spending",
        "Recommendation":
            "Personalized discounts, targeted campaigns and premium trial offers"
    },

    4: {
        "Customer Type": "Young + High Spending",
        "Recommendation":
            "Youth discounts, fashion offers and social-media promotions"
    }
}


# Add Customer Type

customer_dataset["Customer Type"] = customer_dataset[
    "Cluster"
].map(
    lambda cluster:
    recommendations[cluster]["Customer Type"]
)


# Add Recommendation

customer_dataset["Recommendation"] = customer_dataset[
    "Cluster"
].map(
    lambda cluster:
    recommendations[cluster]["Recommendation"]
)


# ============================================================
# 15. FINAL CUSTOMER RECOMMENDATIONS
# ============================================================

print("\n==============================================")
print("FINAL CUSTOMER RECOMMENDATIONS")
print("==============================================")

print(
    customer_dataset[
        [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Cluster",
            "Customer Type",
            "Recommendation"
        ]
    ].to_string()
)


# ============================================================
# 16. CUSTOMER SEGMENT DISTRIBUTION GRAPH
# ============================================================

plt.figure(figsize=(11, 6))

sns.countplot(
    x="Customer Type",
    data=customer_dataset,
    hue="Customer Type",
    legend=False
)

plt.title("Number of Customers in Each Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()


# ============================================================
# 17. MARKETING RECOMMENDATION GRAPH
# ============================================================

recommendation_counts = customer_dataset[
    "Recommendation"
].value_counts()


plt.figure(figsize=(12, 7))

recommendation_counts.plot(
    kind="bar"
)

plt.title(
    "Marketing Recommendations by Customer Segment"
)

plt.xlabel("Marketing Recommendation")
plt.ylabel("Number of Customers")

plt.xticks(
    rotation=30,
    ha="right"
)

plt.tight_layout()
plt.show()


# ============================================================
# 18. CUSTOMER TYPE vs SPENDING SCORE
# ============================================================

plt.figure(figsize=(11, 6))

sns.boxplot(
    x="Customer Type",
    y="Spending Score (1-100)",
    data=customer_dataset,
    hue="Customer Type",
    legend=False
)

plt.title(
    "Spending Score by Customer Segment"
)

plt.xlabel("Customer Type")
plt.ylabel("Spending Score")

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()


# ============================================================
# 19. CUSTOMER TYPE vs ANNUAL INCOME
# ============================================================

plt.figure(figsize=(11, 6))

sns.boxplot(
    x="Customer Type",
    y="Annual Income (k$)",
    data=customer_dataset,
    hue="Customer Type",
    legend=False
)

plt.title(
    "Annual Income by Customer Segment"
)

plt.xlabel("Customer Type")
plt.ylabel("Annual Income (k$)")

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()


# ============================================================
# 20. CUSTOMER SEGMENT SUMMARY
# ============================================================

print("\n==============================================")
print("CUSTOMER SEGMENT SUMMARY")
print("==============================================")

summary = customer_dataset.groupby(
    ["Cluster", "Customer Type"]
).size().reset_index(
    name="Number of Customers"
)

print(summary.to_string(index=False))


# ============================================================
# 21. RECOMMENDATION SUMMARY
# ============================================================

print("\n==============================================")
print("RECOMMENDATION SUMMARY")
print("==============================================")

for cluster, details in recommendations.items():

    number_of_customers = (
        customer_dataset["Cluster"] == cluster
    ).sum()

    print("\nCluster:", cluster)
    print("Customer Type:", details["Customer Type"])
    print("Number of Customers:", number_of_customers)
    print("Recommendation:", details["Recommendation"])


# ============================================================
# 22. SAVE FINAL RESULT
# ============================================================

RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
customer_dataset.to_csv(
    RESULT_PATH,
    index=False
)

print("\n==============================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("==============================================")

print(f"\nResult file saved as:\n{RESULT_PATH}")

print(
    "\nThe system performs:"
    "\n1. Customer Segmentation"
    "\n2. Customer Type Identification"
    "\n3. Personalized Marketing Recommendation"
)

# From the project root: python analysis/customer_segmentation_using_ml.py
