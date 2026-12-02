import os
import sys
import subprocess
import pandas as pd
from kedro.framework.context import KedroContext
from kedro.config import ConfigLoader
from kedro.io import DataCatalog

# DEPRECATED: legacy TimeGAN runner that shells out to a separate TF1 virtualenv.
# Superseded by the in-process `timegan` kedro pipeline (tsgm). Kept for reference.

# Project root, derived from this file's location (src/<pkg>/<file> -> up 2).
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Path to sliced_data_60 CSV
csv_file_path = f"{project_path}/data/03_sliced_data/sliced_data_60.csv"

# Load sliced_data_60 CSV with pandas
sliced_data = pd.read_csv(csv_file_path)

# Save it as a pickle file to be used in TimeGAN.py
sliced_data.to_pickle(f"{project_path}/sliced_data_60.pkl")

# Define the Python environment for running TimeGAN. This points at a separate
# TF1 virtualenv that is NOT part of this project; override via the
# KEDRO_TF1_PYTHON env var if you still use the subprocess approach.
python_path = os.environ.get("KEDRO_TF1_PYTHON", sys.executable)
script_path = f"{project_path}/src/financial_time_series_generation/nodes/TimeGAN.py"

# Set window size
window_size = "60"

# Run TimeGAN script in the correct environment
subprocess.run([python_path, script_path, window_size])

""" import os
print("Current Python Path:", os.getenv('PYTHONPATH')) """  # Check the current environment variables
