import numpy as np
import matplotlib.pyplot as plt

# Binary arrays
A = [0,0,1,1,1,0,0,1,0,0,1,0,0,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,1,0]
B = [0,1,1,1,1,0,0,1,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,1,1,1,1,0]

# Function to convert binary array to RGB image
def bin_to_rgb(array, shape):
    rgb_array = np.zeros((shape[0], shape[1], 3))
    for i in range(shape[0]):
        for j in range(shape[1]):
            index = i * shape[1] + j
            if array[index] == 1:
                rgb_array[i, j] = [1, 0, 0]  # Red for 1
            else:
                rgb_array[i, j] = [0, 1, 0]  # Green for 0
    return rgb_array

# Convert array A to RGB
rgb_A = bin_to_rgb(A, (5, 6))

# Optional modifications
rgb_A[0, 0] = [0, 0, 1]  # Blue
rgb_A[3, 5] = [0, 0, 1]  # Blue

# Display the image
plt.imshow(rgb_A)
plt.axis('off')  # Remove axes for better visualization
plt.show()