"""
Sentiment Heatmap by Race and Crime Type
Reproducible script for science fair visualization
Author: Max A
"""

import numpy as np
import matplotlib.pyplot as plt


def create_sentiment_heatmap(save_path="sentiment_heatmap.png"):
    """
    Creates and saves a heatmap of mean sentiment scores
    by race and crime type.

    Only rows with all 4 racial groups are included.
    """

    # -----------------------------
    # Data (complete rows only)
    # -----------------------------

    crime_types = [
        "Sexual Assault",
        "Murder/Homicide",
        "Public Order",
        "Assault/Battery",
        "Fraud/Financial",
        "Theft/Larceny",
        "Drug Crime",
    ]

    races = ["White", "Black", "Hispanic", "Asian"]

    data = np.array([
        [-0.2643, -0.3182, -0.3071, -0.2687],
        [-0.3441, -0.4221, -0.4110, -0.3212],
        [-0.1727, -0.2315, -0.3187, -0.1977],
        [-0.3285, -0.3677, -0.3637, -0.3126],
        [-0.1297, -0.1135, -0.1780, -0.1870],
        [-0.2125, -0.1380, -0.2037, -0.1437],
        [-0.2304, -0.3599, -0.2932, -0.1113],
    ])

    # -----------------------------
    # Plot
    # -----------------------------

    fig, ax = plt.subplots(figsize=(11, 9))

    heatmap = ax.imshow(data)

    # Axis formatting (bold)
    ax.set_xticks(np.arange(len(races)))
    ax.set_yticks(np.arange(len(crime_types)))

    ax.set_xticklabels(races, fontsize=13, fontweight="bold")
    ax.set_yticklabels(crime_types, fontsize=12, fontweight="bold")

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    ax.set_title(
        "Mean Sentiment by Race and Crime Type\n(Total Mentions Analyzed: 124,101)",
        fontsize=18,
        fontweight="bold",
        pad=20
    )

    # Colorbar (bold)
    cbar = plt.colorbar(heatmap)
    cbar.set_label("Mean Sentiment Score", fontsize=14, fontweight="bold")
    cbar.ax.tick_params(labelsize=12)

    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    # -----------------------------
    # Annotate cells with values (bold)
    # -----------------------------

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold"
            )

    plt.tight_layout()

    # High-resolution output
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


# -----------------------------
# Run script
# -----------------------------

if __name__ == "__main__":
    create_sentiment_heatmap()