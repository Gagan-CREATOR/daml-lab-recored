import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ydata_profiling import ProfileReport
from IPython.display import display, HTML  # ✅ Corrected import

# ✅ Use the correct dataset path (update if needed)
file_path = r"C:\Users\gnoob\Downloads\Iris.csv"

# ✅ Check if file exists before loading
import os
if not os.path.exists(file_path):
    print(f"❌ File not found: {file_path}")
else:
    # Load the dataset
    df = pd.read_csv(file_path)
    print("✅ File loaded successfully!\n")

    # Display first 10 rows
    print("🔹 First 10 Rows:")
    print(df.head(10), "\n")

    # Display dataset info
    print("🔹 Dataset Info:")
    df.info()
    print("\n")

    # Generate EDA report
    print("📊 Generating EDA report (this may take a few seconds)...")
    prof = ProfileReport(df, title="IRIS Dataset Profiling Report", explorative=True)

    # Save report as HTML file
    prof.to_file(output_file='EDA.html')
    print("✅ EDA report saved as 'EDA.html'")

    # Display report inside notebook (optional, works only in Jupyter)
    display(HTML(prof.to_html()))
