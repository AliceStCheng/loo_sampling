import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from wilds.datasets.celeba_dataset import CelebADataset
import pandas as pd
import os

"""

TEST ME!


"""

class CelebADatasetWrapper:
    def __init__(self, device, seed=0):
        # Initialize dataset
        self.dataset = CelebADataset(download=True)  # download=True first time
        self.batch_size = 4
        self.seed = seed

        # Validate dataset
        assert self.dataset._y_array.shape[0] == self.dataset._metadata_array.shape[0]
        assert self.dataset.data_dir == 'data/celeba'

        # Load metadata
        self.metadata_df = pd.read_csv(os.path.join(self.dataset.data_dir, 'metadata.csv'))
        self.y_array = self.metadata_df['y'].values  # Target is "blond hair"
        self.n_classes = 2

        # Define confounder and groups
        # WILDS paper: gender ("male") is often used as confounder for hair color
        self.confounder_array = self.metadata_df['male'].values
        self.n_confounders = 1
        n_groups = pow(2, 2)
        self.group_array = (self.y_array * (n_groups // 2) + self.confounder_array).astype('int')

        # Extract filenames and splits
        self.filename_array = self.metadata_df['filename'].values
        self.split_array = self.metadata_df['split'].values
        self.split_dict = {'train': 0, 'val': 1, 'test': 2}

        # Transforms
        self.train_transform = self.get_transform(train=True, augment_data=False)
        self.eval_transform = self.get_transform(train=False, augment_data=False)

        # Subsets
        self.train_dataset = self.dataset.get_subset('train', transform=self.train_transform)
        self.val_dataset = self.dataset.get_subset('val', transform=self.eval_transform)
        self.test_dataset = self.dataset.get_subset('test', transform=self.eval_transform)

        self.train_vars_dataset = TensorDataset(self.train_dataset)

        g = torch.Generator()
        g.manual_seed(self.seed)

        # Dataloaders
        self.trainloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, generator=g)
        self.trainloader_eval = DataLoader(self.train_dataset, batch_size=128, shuffle=False, generator=g)
        self.trainloader_vars = DataLoader(self.train_vars_dataset, batch_size=128, shuffle=False, generator=g)
        self.val_loader = DataLoader(self.val_dataset, batch_size=128, shuffle=False, generator=g)
        self.test_loader = DataLoader(self.test_dataset, batch_size=128, shuffle=False, generator=g)

    def get_transform(self, train, augment_data):
        target_resolution = (224, 224)
        if (not train) or (not augment_data):
            transform = transforms.Compose([
                transforms.Resize(target_resolution),
                transforms.CenterCrop(target_resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.RandomResizedCrop(target_resolution, scale=(0.7, 1.0), ratio=(0.75, 1.3333)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        return transform


class TensorDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __getitem__(self, idx):
        img, label = self.original_dataset[idx][:2]
        return img, label

    def __len__(self):
        return len(self.original_dataset)
