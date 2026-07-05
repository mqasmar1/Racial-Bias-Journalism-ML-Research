import numpy as np
import matplotlib.pyplot as plt

crime_types = [
    "Sexual Assault/Rape",
    "Murder/Homicide",
    "Public Order Offense",
    "Assault/Battery",
    "Fraud/Financial Crime",
    "Theft/Larceny",
    "Drug-Related Crime"
]

races = ["White", "Black", "Hispanic", "Asian"]

data = np.array([
    [-0.3154, -0.2964, -0.3165, -0.3222],
    [-0.3380, -0.3698, -0.3865, -0.3712],
    [-0.2816, -0.3264, -0.3520, -0.2614],
    [-0.3405, -0.3761, -0.3343, -0.3294],
    [-0.2772, -0.2582, -0.3125, -0.3146],
    [-0.2911, -0.3472, -0.2399, -0.2770],
    [-0.3220, -0.3293, -0.2354, -0.2060]
])

# Heatmap
fig, ax = plt.subplots(figsize=(10,6))

heatmap = ax.imshow(
    data,
    cmap="YlGnBu_r",   # reversed so blue = most negative
    aspect="auto",
    vmin=-0.40,       # force stronger contrast
    vmax=-0.20
)

ax.set_xticks(np.arange(len(races)))
ax.set_yticks(np.arange(len(crime_types)))
ax.set_xticklabels(races)
ax.set_yticklabels(crime_types)

plt.xticks(rotation=45)

# Show values inside cells

for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        ax.text(
            j,
            i,
            f"{data[i,j]:.3f}",
            ha="center",
            va="center",
            color="black",
            fontsize=10
        )

# Colorbar
cbar = plt.colorbar(heatmap)
cbar.set_label("Mean Sentiment Score")

plt.title("Sentiment by Race and Crime Type")

plt.tight_layout()
plt.show()