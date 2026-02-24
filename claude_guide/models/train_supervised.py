# Train a supervised model where the input is bad data, and the output is good data

import csv
import pandas as pd



'''
Loads '''
def load_paired_data(csv_path, exercise):
    file = pd.read_csv(csv_path)

    excercise_columns = file[f'{exercise}']
