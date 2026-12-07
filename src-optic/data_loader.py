"""MNIST and Wine data loaders. Wine min-max scaling is fitted on the training split."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, TensorDataset, DataLoader


class MNISTDataset(Dataset):
    def __init__(self, data, targets, normalize, range_val):
        self.data, self.targets = data, targets
        self.normalize, self.range_val = normalize, range_val

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx].view(-1)
        one_hot_label = torch.zeros(10)
        one_hot_label[self.targets[idx]] = 1
        image = image * (self.range_val[1] - self.range_val[0]) + self.range_val[0]
        one_hot_label = one_hot_label * (self.range_val[1] - self.range_val[0]) + self.range_val[0]
        return image, one_hot_label


def load_mnist(batch_size, shuffle=True, normalize="minmax", range_val=[0, 1],
               root="./data", download=False):
    from torchvision import datasets
    train = datasets.MNIST(root=root, train=True, download=download)
    test = datasets.MNIST(root=root, train=False, download=download)
    train = MNISTDataset(train.data / 255.0, train.targets, normalize, range_val)
    test = MNISTDataset(test.data / 255.0, test.targets, normalize, range_val)
    return (DataLoader(train, batch_size=batch_size, shuffle=shuffle),
            DataLoader(test, batch_size=batch_size, shuffle=shuffle))


def load_csv_dataset_train_test(file_path, target_column, batch_size, shuffle,
                                normalize, num_classes, range_val, units_per_class,
                                test_ratio=0.2, random_seed=42):
    import pandas as pd
    if num_classes is None or units_per_class != 1:
        raise ValueError("Paper CSV loading supports classification with one unit per class")
    df = pd.read_csv(file_path, sep=",")
    y, x = df[target_column].values, df.drop(columns=[target_column]).values
    np.random.seed(random_seed)
    indices = np.random.permutation(len(x))
    split = int(len(x) * (1 - test_ratio))
    train_idx, test_idx = indices[:split], indices[split:]
    train = torch.tensor(x[train_idx], dtype=torch.float32)
    test = torch.tensor(x[test_idx], dtype=torch.float32)

    if normalize == "minmax":
        minimum, maximum = train.min(dim=0, keepdim=True)[0], train.max(dim=0, keepdim=True)[0]
        train = ((train - minimum) / (maximum - minimum)) * (range_val[1] - range_val[0]) + range_val[0]
        test = ((test - minimum) / (maximum - minimum)) * (range_val[1] - range_val[0]) + range_val[0]
    elif normalize == "standard":
        mean, std = train.mean(dim=0, keepdim=True), train.std(dim=0, keepdim=True)
        train, test = (train - mean) / std, (test - mean) / std
    elif normalize is not None:
        raise ValueError("normalize must be minmax, standard or None")

    train_y = F.one_hot(torch.tensor(y[train_idx], dtype=torch.long), num_classes).float()
    test_y = F.one_hot(torch.tensor(y[test_idx], dtype=torch.long), num_classes).float()
    train_y = train_y * (range_val[1] - range_val[0]) + range_val[0]
    test_y = test_y * (range_val[1] - range_val[0]) + range_val[0]
    return (DataLoader(TensorDataset(train, train_y), batch_size, shuffle),
            DataLoader(TensorDataset(test, test_y), batch_size, shuffle))


class NumpyPermutationSampler(torch.utils.data.Sampler):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        return iter(np.random.permutation(len(self.dataset)).tolist())
