import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os

image_path = input("Enter image path: ").strip()

if not os.path.isfile(image_path):
    print(f"Error: File not found at '{image_path}'")
    exit()

image = cv2.imread(image_path)

if image is None:
    print("Error: Unable to load image. Check the file path or format.")
    exit()

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


image = cv2.resize(image, (600, 400))
pixels = image.reshape((-1, 3))


num_colors = 6
kmeans = KMeans(n_clusters=num_colors)
kmeans.fit(pixels)

colors = kmeans.cluster_centers_.astype(int)
labels = kmeans.labels_
counts = np.bincount(labels)


sorted_indices = np.argsort(-counts)
colors = colors[sorted_indices]
counts = counts[sorted_indices]


def plot_palette(colors, counts):
    total = sum(counts)
    ratios = [count / total for count in counts]

    start = 0
    plt.figure(figsize=(8, 2))
    for i in range(len(colors)):
        end = start + ratios[i]
        plt.fill_between([start, end], 0, 1, color=colors[i]/255)
        plt.text((start + end) / 2, 0.5, f"#{''.join(f'{c:02X}' for c in colors[i])}", 
                 ha='center', va='center', fontsize=8)
        start = end

    plt.axis("off")
    plt.title("Extracted Color Palette")
    plt.tight_layout()
    plt.show()

plot_palette(colors, counts)
