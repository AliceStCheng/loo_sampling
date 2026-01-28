import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from wilds.common.data_loaders import get_train_loader
from wilds.datasets.waterbirds_dataset import WaterbirdsDataset
import pandas as pd
import os
import numpy as np

class WBDataset:
    def __init__(self, seed, batch_size=128):
        # Initialize dataset
        self.dataset = WaterbirdsDataset(download=True) # set to True if it's the first run.
        self.batch_size = batch_size
        # self.batch_size = 4 # should be 4 but the plot was generated with 10
        self.seed = seed

        # Load metadata
        self.metadata_df = pd.read_csv(os.path.join(self.dataset.data_dir, 'metadata.csv'))
        self.y_array = self.metadata_df['y'].values
        self.n_classes = 2

        # Define confounder and groups
        self.confounder_array = self.metadata_df['place'].values # 0 for land, 1 for water
        self.n_confounders = 1
        n_groups = pow(2, 2)
        self.group_array = (self.y_array * (n_groups / 2) + self.confounder_array).astype('int')

        # Extract filenames and splits
        self.filename_array = self.metadata_df['img_filename'].values
        self.split_array = self.metadata_df['split'].values
        self.split_dict = {'train': 0, 'val': 1, 'test': 2}

        self.train_transform = self.get_transform_cub(train=True, augment_data=False)
        self.eval_transform = self.get_transform_cub(train=False, augment_data=False)      
    
        self.train_dataset = self.dataset.get_subset('train', transform=self.train_transform)
        self.val_dataset = self.dataset.get_subset('val', transform=self.eval_transform)
        self.test_dataset = self.dataset.get_subset('test', transform=self.eval_transform)

        self.train_vars_dataset = TensorDataset(self.train_dataset)

        g = torch.Generator()
        g.manual_seed(self.seed)

        loader_kwargs = {
            'batch_size': self.batch_size,
            'num_workers': 4,       # Allows 4 CPU cores to load data in parallel
            'pin_memory': True,     # speeds up transfer from CPU RAM to GPU VRAM
            'generator': g
        }

        eval_kwargs = {
            'batch_size': 128, 
            'num_workers': 4, 
            'pin_memory': True, 
            'generator': g
        }

        # Create dataloaders
        self.trainloader = DataLoader(self.train_dataset, shuffle=True, **loader_kwargs)
        self.trainloader_eval = DataLoader(self.train_dataset, shuffle=False, **eval_kwargs)
        self.trainloader_vars = DataLoader(self.train_vars_dataset, shuffle=False, **eval_kwargs)
        self.val_loader = DataLoader(self.val_dataset, shuffle=False, **eval_kwargs)
        self.test_loader = DataLoader(self.test_dataset, shuffle=False, **eval_kwargs)

    def get_transform_cub(self, train, augment_data):
        scale = 256.0 / 224.0
        target_resolution = (224, 224)
        assert target_resolution is not None

        if (not train) or (not augment_data):
            transform = transforms.Compose([
                transforms.Resize((int(target_resolution[0] * scale), int(target_resolution[1] * scale))),
                transforms.CenterCrop(target_resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.RandomResizedCrop(
                    target_resolution,
                    scale=(0.7, 1.0),
                    ratio=(0.75, 1.3333333333333333),
                    interpolation=2),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        return transform

    def load_images_to_tensor(self, split, device):
        # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        split_idx = self.split_dict[split]
        transform = self.train_transform if split == 'train' else self.eval_transform

        mask = self.split_array == split_idx
        filenames = self.filename_array[mask]
        labels = self.y_array[mask]
        groups = self.group_array[mask]

        images = []
        for filename in filenames:
            img_path = os.path.join(self.dataset.data_dir, filename)
            image = Image.open(img_path).convert('RGB')
            image = transform(image)
            images.append(image)

        images_tensor = torch.stack(images).to(device)
        labels_tensor = torch.tensor(labels, dtype=torch.long).to(device)
        groups_tensor = torch.tensor(groups, dtype=torch.long).to(device)
        

        return images_tensor, labels_tensor, groups_tensor        

class TensorDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __getitem__(self, idx):
        img, label = self.original_dataset[idx][:2]  # Only keep img and label
        return img, label

    def __len__(self):
        return len(self.original_dataset)
