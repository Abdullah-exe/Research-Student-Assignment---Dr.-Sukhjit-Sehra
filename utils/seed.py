import random
import numpy as np
import torch


def set_random_seed(random_seed = 42):

    random.seed(random_seed)

    np.random.seed(random_seed)

    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True