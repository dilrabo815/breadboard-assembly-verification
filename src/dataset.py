import pandas as pd
from torch.utils.data import Dataset

from .common import CLASSES, load_rgb


class BreadboardDataset(Dataset):
    def __init__(self, index_csv: str, split: str, transform, include_augmented: bool = True):
        df = pd.read_csv(index_csv)
        df = df[df.split == split]
        if not include_augmented and "augmented" in df:
            df = df[df.augmented == 0]
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.targets = [CLASSES.index(lbl) for lbl in self.df.label]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        return self.transform(load_rgb(row.path)), self.targets[i]
