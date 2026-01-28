import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from wilds.datasets.celebA_dataset import CelebADataset
import pandas as pd
import os

"""

TEST ME!


"""

class CelebA:
    def __init__(self, seed=0, batch_size=128):
        # Initialize dataset
        self.dataset = CelebADataset(root_dir='data_resized', download=False)  # download=True first time
        self.batch_size = batch_size
        self.seed = seed

        # Validate dataset
        print(self.dataset.data_dir) # data/celebA_v1.0
        assert self.dataset._y_array.shape[0] == self.dataset._metadata_array.shape[0]
        # assert self.dataset.data_dir == 'data/celebA_v1.0'

        # Load metadata
        # self.metadata_df = pd.read_csv(os.path.join(self.dataset.data_dir, 'metadata.csv'))
        # self.y_array = self.metadata_df['y'].values  # Target is "blond hair"
        self.y_array = self.dataset.y_array
        self.metadata_array = self.dataset.metadata_array
        self.n_classes = 2

        # Define confounder and groups
        # WILDS paper: gender ("male") is often used as confounder for hair color
        # self.confounder_array = self.metadata_df['male'].values
        self.group_array = self.dataset._eval_grouper.metadata_to_group(self.metadata_array)
        self.n_groups = 4
        # self.confounder_array = self.dataset.metadata_array[:, 0]#.numpy()
        # self.n_confounders = 1
        # n_groups = pow(2, 2)
        # self.group_array = (self.y_array * (n_groups // 2) + self.confounder_array).int()

        # Extract filenames and splits
        # self.filename_array = self.metadata_df['filename'].values
        # self.split_array = self.dataset.split_array
        # # self.split_array = self.metadata_df['split'].values
        # self.split_dict = {'train': 0, 'val': 1, 'test': 2}
        # self.group_array = self.dataset._eval_grouper.metadata_to_group(self.metadata_array)

        # Transforms
        self.train_transform = self.get_transform(train=True, augment_data=False) # may have to be true here
        self.eval_transform = self.get_transform(train=False, augment_data=False)

        # Subsets
        self.train_dataset = self.dataset.get_subset('train', transform=self.train_transform)
        self.val_dataset = self.dataset.get_subset('val', transform=self.eval_transform)
        self.test_dataset = self.dataset.get_subset('test', transform=self.eval_transform)

        self.train_vars_dataset = TensorDataset(self.train_dataset)

        g = torch.Generator()
        g.manual_seed(self.seed)

        loader_kwargs = {
            'batch_size': self.batch_size,
            'num_workers': 12,       # Allows 4 CPU cores to load data in parallel
            'pin_memory': True,     # speeds up transfer from CPU RAM to GPU VRAM
            'generator': g
        }

        eval_kwargs = {
            'batch_size': 128, 
            'num_workers': 12, 
            'pin_memory': True, 
            'generator': g
        }

        # Dataloaders
        self.trainloader = DataLoader(self.train_dataset, shuffle=True, **loader_kwargs)
        self.trainloader_eval = DataLoader(self.train_dataset, shuffle=False, **eval_kwargs)
        self.trainloader_vars = DataLoader(self.train_vars_dataset, shuffle=False, **eval_kwargs)
        self.val_loader = DataLoader(self.val_dataset, shuffle=False, **eval_kwargs)
        self.test_loader = DataLoader(self.test_dataset, shuffle=False, **eval_kwargs)

    def get_transform(self, train, augment_data):
        # target_resolution = (224, 224)
        
        # Base normalization
        stats = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        if train and augment_data:
            return transforms.Compose([
                # transforms.Resize(target_resolution),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*stats)
            ])
        else:
            return transforms.Compose([
                # transforms.Resize(target_resolution),
                transforms.ToTensor(),
                transforms.Normalize(*stats)
            ])


class TensorDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __getitem__(self, idx):
        img, label = self.original_dataset[idx][:2]
        return img, label

    def __len__(self):
        return len(self.original_dataset)
