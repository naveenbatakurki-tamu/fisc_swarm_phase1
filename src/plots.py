# src/plots.py
import matplotlib.pyplot as plt

def scatter_field(df, value_col, title):
    plt.figure(figsize=(10, 3))
    plt.scatter(df["xc"], df["zc"], c=df[value_col], cmap="viridis", s=60)
    plt.colorbar(label=value_col)
    plt.xlabel("x")
    plt.ylabel("z")
    plt.title(title)
    plt.tight_layout()
    plt.show()