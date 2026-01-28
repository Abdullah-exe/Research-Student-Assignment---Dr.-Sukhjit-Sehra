import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import h5py
from statsmodels.graphics.tsaplots import plot_acf
from typing import Literal, get_args
from matplotlib.ticker import FixedLocator

DayOfTheWeek = Literal['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
GroupingPeriod = Literal['day_of_week', 'hour_of_day']

days_decoder = { i: d for i, d in enumerate(get_args(DayOfTheWeek))}


class DataAnalysis:
    def __init__(self, dataset_path, graph_path):

        self.dataset_path = dataset_path
        self.graph_path = graph_path

        self.df = self.load_dataset()
        self.sensor_ids, self.node_ids, self.adj_matrix = self.load_graph()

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

        if isinstance(graph_data, list) and len(graph_data) >= 3:
            sensor_ids = graph_data[0]
            node_ids   = graph_data[1]
            adj_matrix = graph_data[2]
        else:
            raise ValueError("Unexpected structure in the pickle file.")

        return sensor_ids, node_ids, adj_matrix

    def pick_initial_sensors_with_sorted_index(self, num_initial_sensors):

        df_initial_sensors = self.df[list(self.df.columns[:num_initial_sensors])]
        df_initial_sensors = df_initial_sensors.sort_index()
        return df_initial_sensors

    def time_range_slice(self, dataframe, start, end):

        mask = (dataframe.index >= start) & (dataframe.index <= end)
        dataframe_slice = dataframe.loc[mask]
        return dataframe_slice

    def plot_speed_distribution(self, dataframe):

        sensors = list(dataframe.columns)
        subset = dataframe

        plt.figure(figsize=(12, 4))
        for col in sensors:
            plt.plot(subset.index, subset[col], label=col)
        plt.xlabel('Time')
        plt.ylabel('Traffic speed/flow')
        plt.title('Speed distribution for the selected sensors')
        plt.legend()
        plt.tight_layout()


    def plot_autocorrelation(self, dataframe, lags):

        n = len(dataframe)
        ncols = 3
        nrows = int(np.ceil(n / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=(3.5*ncols, 2.6*nrows))
        axes = np.array(axes).reshape(-1)

        for ax, sensor in zip(axes, dataframe):
            series = pd.Series(self.df.loc[:, sensor]).dropna()
            plot_acf(series, lags=lags, ax=ax, zero=False)
            ax.set_title(f"Sensor {sensor}")
            ax.set_xlabel("Lag (5-minute steps)")
            ax.set_ylabel("ACF")

        for ax in axes[len(dataframe):]:
            ax.axis("off")

        fig.suptitle("autocorrelation for the selected sensors", y=1.02)
        plt.tight_layout()

    
    def plot_daily_speed_variation(self, dataframe):

        fig, axes = plt.subplots(3, 3, figsize=(15, 10))
        subplot_indices = [(r, c) for r in range(3) for c in range(3)]

        for day_index, subplot_index in zip(range(7), subplot_indices):

            day_data = dataframe[dataframe.index.dayofweek == day_index]

            first_day = day_data.index.to_period('D')[0]
            first_day_data = day_data[day_data.index.to_period('D') == first_day]
            first_day_data = first_day_data.groupby(first_day_data.index.hour).mean()

            for n in first_day_data.columns:
                node_df = first_day_data[n]
                if day_index != 0:
                    label=None
                else:
                    label=f'Node ID: {n}'
                axes[subplot_index].plot(node_df.index.values, node_df.values, label=label)

            axes[subplot_index].set_title(days_decoder[day_index])
            axes[subplot_index].set_xlabel('Hour')
            axes[subplot_index].set_ylabel('Speed (km/h)')
            ticks_loc = axes[subplot_index].get_xticks().tolist()
            xticks = [f'{int(t):02d}:00' for t in ticks_loc]
            axes[subplot_index].xaxis.set_major_locator(FixedLocator(ticks_loc))
            axes[subplot_index].set_xticklabels(xticks)

        for subplot_index in subplot_indices[7:]:
            fig.delaxes(axes[subplot_index])

        plt.suptitle('Speed of the nodes in the given dataframe during the first week.', fontsize=14)
        plt.tight_layout()
        plt.figlegend(loc='lower center', ncol=1, bbox_to_anchor=(0.52, 0.15), fontsize=12)

        plt.show()


    def plot_average_speed_by_hour(self, dataframe):


        dataframe_with_nans = dataframe.replace(0, np.nan)

        grouped_by_hour_of_day = self._get_grouped_dataframe_by_period(
            dataframe_with_nans, 'hour_of_day')
        grouped_mean = grouped_by_hour_of_day.mean(axis=1, skipna=True)
        
        plt.figure(figsize=(15, 10))
        plt.plot([f'{int(t):02d}:00' for t in grouped_mean.index],
                grouped_mean.values)
        plt.xticks(plt.xticks()[0][::2])
        plt.title('Average speed per hour')
        plt.show()

    def _get_grouped_dataframe_by_period(self, df, period):

        grouping_criteria = {
            'day_of_week': df.index.day_of_week,
            'hour_of_day': df.index.hour,
        }
        assert period in get_args(GroupingPeriod), \
        'The `period` parameter must be one of the following: ' +\
        ', '.join(get_args(GroupingPeriod)) + '.'


        grouped = df.groupby(grouping_criteria[period])

        grouped = grouped.mean()

        return grouped

    
    def plot_average_speed_by_day(self, dataframe):

        dataframe_with_nans = dataframe.replace(0, np.nan)

        grouped_by_hour_of_day = self._get_grouped_dataframe_by_period(
            dataframe_with_nans, 'day_of_week')
        grouped_mean = grouped_by_hour_of_day.mean(axis=1, skipna=True)
        
        plt.figure(figsize=(15, 10))
        plt.plot(grouped_mean.index.map(days_decoder), grouped_mean.values)
        plt.title('Average speed per week day')
        plt.show()

    def get_node_values_statistics(self, node_values, feature_names, has_day_of_week):

        n_timesteps, n_nodes, n_features = node_values.shape

        node_values = np.reshape(node_values, (n_timesteps * n_nodes, n_features))

        if has_day_of_week:
            day_of_the_week = np.argmax(node_values[:, -7:], axis=1)
            node_values = node_values[:, :-7]
            node_values = np.concatenate(
                (node_values, day_of_the_week[:, None]), axis=1)

        return pd.DataFrame(node_values, columns=feature_names)