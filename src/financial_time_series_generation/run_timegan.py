import subprocess
import pandas as pd
from kedro.framework.context import KedroContext
from kedro.config import ConfigLoader
from kedro.io import DataCatalog

# Set project path
project_path = "/home/tinaz/my_projects/time-series-generation-kedro/financial-time-series-generation"

# Path to sliced_data_20 CSV
csv_file_path = f"{project_path}/data/03_sliced_data/sliced_data_20.csv"

# Load sliced_data_20 CSV with pandas
sliced_data = pd.read_csv(csv_file_path)

# Save it as a pickle file to be used in TimeGAN.py
sliced_data.to_pickle(f"{project_path}/sliced_data_20.pkl")

# Define the Python environment for running TimeGAN
python_path = "/home/tinaz/my_projects/time-series-generation-kedro/kedro_tf1_env/bin/python"
script_path = f"{project_path}/src/financial_time_series_generation/nodes/TimeGAN.py"

# Set window size
window_size = '20'

# Run TimeGAN script in the correct environment
subprocess.run([python_path, script_path, window_size])

""" import os
print("Current Python Path:", os.getenv('PYTHONPATH')) """  # Check the current environment variables
