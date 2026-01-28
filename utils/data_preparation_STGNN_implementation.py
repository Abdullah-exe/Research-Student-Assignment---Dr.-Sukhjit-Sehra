import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split

class DataPreparationSTGNNImplementation:

    def __init__(self, dataset_path, graph_path):

        self.dataset_path = dataset_path
        self.graph_path = graph_path

        self.df = self.load_dataset()

    def load_dataset(self):

        df = pd.read_hdf(self.dataset_path, 'df')

        if df.shape[1] > 1 and df.iloc[:, 0].dtype == 'object':
            df = df.iloc[:, 1:]
        df = df.apply(pd.to_numeric, errors='coerce')

        if df.isna().any().any():
            df = df.fillna(method='ffill').fillna(method='bfill')

        return df

    def load_graph(self):

        with open(self.graph_path, 'rb') as f:
            graph_data = pickle.load(f, encoding='latin1')

        return graph_data


    def get_node_values_dataframe(self):

        node_values_df = self.df.copy()
        return node_values_df

    def get_node_values_numpy_matrix(self, node_values_df, time_aggregations):

        node_values_np = node_values_df.to_numpy()
        times_np = node_values_df.index.values
        # Expand the dimension of the dataframe to (T, N, F)
        node_values_np = np.expand_dims(node_values_df.to_numpy(), axis=-1)

        for t in time_aggregations:
            if t == 'time_of_day':
                node_values_np = self._add_encoded_time_of_the_day(
                    node_values_np, node_values_df)
            elif t == 'day_of_week':
                node_values_np = self._add_encoded_day_of_the_week(
                    node_values_np, node_values_df)

        # Add the timesteps as a last feature.
        # Get the number of nodes in the dataframe.
        _, n_nodes = node_values_df.shape

        # Create a new column containing the time information.
        node_times = np.expand_dims(node_values_df.index.values, axis=-1)
        # Repeat for each node the time information at a specific timestamp.
        node_times = np.repeat(node_times, n_nodes, axis=1)

        return node_values_np, node_times


    def _add_encoded_time_of_the_day(self, node_values_np, node_values_df):
        
        # Encode the time of the day.
        time_of_the_day = np.array(
            [d.hour * 60 + d.minute 
            for d in pd.to_datetime(node_values_df.index.values)])

        # Get the minimum and maximum values of the selected criteria.
        min_value, max_value = (0, 23 * 60 + 59)
        # Scale the time information between 0 and 1.
        time_of_the_day = (time_of_the_day - min_value) / (max_value - min_value)

        # Get the number of nodes in the dataframe.
        _, n_nodes = node_values_df.shape

        # Add a dimension to the time of the day array.
        time_of_the_day = np.expand_dims(time_of_the_day, axis=-1)
        # Repeat for each node the time information at a specific timestamp.
        time_of_the_day = np.repeat(time_of_the_day, n_nodes, axis=1)

        # Insert the time information as a new feature in the node values.
        node_values_np = np.insert(node_values_np, node_values_np.shape[-1],
                                values=time_of_the_day, axis=-1)

        return node_values_np


    def _add_encoded_day_of_the_week(self, node_values_np, node_values_df):
        
        # Encode the time of the day.
        day_of_the_week = np.array(node_values_df.index.day_of_week)

        # One hot encode the time information.
        day_of_the_week = np.eye(7)[day_of_the_week]

        # Get the number of nodes in the dataframe.
        _, n_nodes = node_values_df.shape

        # Add a dimension to the day of the week array.
        day_of_the_week = np.expand_dims(day_of_the_week, axis=1)

        # Repeat for each node the time information at a specific timestamp.
        day_of_the_week = np.repeat(day_of_the_week, n_nodes, axis=1)

        # Insert the day of the week information as the last 7 features of the last axis
        node_values_np = np.concatenate((node_values_np, day_of_the_week), axis=-1)

        return node_values_np

    def train_test_val_split(self, node_values, node_times, test_size, val_size):

        x_train, x_test, train_times, test_times = train_test_split(
            node_values, node_times, test_size=test_size, shuffle=False)
        
        x_train, x_val, train_times, val_times = train_test_split(
            x_train, train_times, test_size=val_size, shuffle=False)

        return x_train, x_val, x_test, train_times, val_times, test_times
