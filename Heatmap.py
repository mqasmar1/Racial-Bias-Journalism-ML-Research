import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# Manually enter mean sentiment values
# ------------------------------

data = {
    "Crime Type": [
        "Sexual Assault/Rape",
        "Murder/Homicide",
        "Public Order Offense",
        "Assault/Battery",
        "Fraud/Financial Crime",
        "Theft/Larceny",
        "Drug-Related Crime",
    ],
    "white":    [-0.2643, -0.3441, -0.1727, -0.3285, -0.1297, -0.2125, -0.2304],
    "black":    [-0.3182, -0.4221, -0.2315, -0.3677, -0.1135, -0.1380, -0.3599],
    "hispanic": [-0.3071, -0.4110, -0.3187, -0.3637, -0.1780, -0.2037, -0.2932],
    "asian":    [-0.2687, -0.3212, -0.1977, -0.3126, -0.1870, -0.1437, -0.1113],
}

df = pd.DataFrame(data).set_index("Crime Type")

# ------------------------------
# Heatmap
# ------------------------------

plt.figure(figsize=(10, 8))

im = plt.imshow(df)

plt.xticks(
    np.arange(len(df.columns)),
    df.columns,
    fontsize=14
)

plt.yticks(
    np.arange(len(df.index)),
    df.index,
    fontsize=13
)

plt.title("Mean Sentiment by Race (Crime Types with All 4 Groups)", fontsize=16)

cbar = plt.colorbar(im)
cbar.set_label("Mean Sentiment", fontsize=13)

# Add values inside cells
for i in range(df.shape[0]):
    for j in range(df.shape[1]):
        val = df.iloc[i, j]
        plt.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=11)

plt.tight_layout()
plt.show()