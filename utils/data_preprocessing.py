import torch
import numpy as np

class Scaler():

    def __init__(self, x: torch.FloatTensor, has_day_of_week: bool) -> None:

        self.has_day_of_week = has_day_of_week

        with torch.no_grad():
            x = x.clone()
            self.mean = torch.mean(x, dim=(-3, -2))
            self.std = torch.std(x, dim=(-3, -2))

            if has_day_of_week:
                self.mean[-7:] = 0.
                self.std[-7:] = 1.
                

    def scale(self, x: torch.FloatTensor) -> torch.FloatTensor:

        x = x.clone()
        n_features = x.shape[-1]
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        x = (x - mean[:n_features]) / std[:n_features]
        return x

    def un_scale(self, x: torch.FloatTensor) -> torch.FloatTensor:

        x = x.clone()
        n_features = x.shape[-1]
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        x = x * std[:n_features] + mean[:n_features]
        return x


def get_dataset_by_sliding_window(dataset, time_dataset, x_stepsize, y_stepsize, overlapping=True):

    x, x_time, y, y_time = [], [], [], []
    i = 0

    while True:
        # Get the current index position of the sliding window on the
        # dataset.
        if overlapping:
            index = i
        else:
            index = y_stepsize * i + x_stepsize * i

        # Stop the iteration if the sliding window overflows the dataset.
        if index + x_stepsize + y_stepsize > len(dataset):
            break

        # Apply the sliding window on the data and assign the result
        # on the respective divisions.
        x.append(dataset[index : index + x_stepsize])
        x_time.append(time_dataset[index : index + x_stepsize])
        y.append(dataset[index + x_stepsize : index + x_stepsize + y_stepsize])
        y_time.append(
            time_dataset[index + x_stepsize : index + x_stepsize + y_stepsize])

        # Increase the iteration count.
        i += 1

    # Stack the results.
    return np.stack(x), np.stack(y), np.stack(x_time), np.stack(y_time)
