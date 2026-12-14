CALIFORNIA HOUSING PROJECT DATA PACK

Files:
1. sample_housing_data_SYNTHETIC.csv
   - 1,000 generated sample rows for testing your code immediately.
   - This is NOT the official California Housing dataset.
   - Do not describe it as real-world collected data in your report.

2. download_real_dataset.py
   - Downloads the official California Housing dataset using scikit-learn.
   - Requires internet access the first time it runs.
   - Creates california_housing.csv (20,640 rows; 8 input features + target).

How to use in VS Code:
1. Extract this ZIP into your project folder.
2. Open the folder in VS Code.
3. In the terminal run:
   python -m pip install pandas scikit-learn
4. To download the official dataset, run:
   python download_real_dataset.py
5. Your real dataset will be saved as california_housing.csv.

Official dataset information:
- 20,640 observations and 8 numeric input features.
- Target: median house value, in units of $100,000.
- Documentation:
  https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html

If the download still fails due to network restrictions, use the synthetic CSV
only to test your application, and mention clearly that it is synthetic.
