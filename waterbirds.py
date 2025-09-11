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
    def __init__(self, device, seed=0):
        # Initialize dataset
        self.dataset = WaterbirdsDataset(download=True) # set to True if it's the first run.
        # self.batch_size = 128
        self.batch_size =4 # should be 4 but the plot was generated with 10
        self.seed = seed

        # Validate dataset structure
        assert self.dataset._y_array.shape == self.dataset._input_array.shape
        assert self.dataset.data_dir == 'data/waterbirds_v1.0'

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
        

        # Create tensor datasets - confounder array is above this (around line 28)
        # self.train_imgs, self.train_labels, self.tr_groups_tensor = self.load_images_to_tensor('train', device)
        # self.val_imgs, self.val_labels, self.val_groups_tensor = self.load_images_to_tensor('val', device)
        # self.test_imgs, self.test_labels, self.test_groups_tensor = self.load_images_to_tensor('test', device)
        self.train_dataset = self.dataset.get_subset('train', transform=self.train_transform)
        self.val_dataset = self.dataset.get_subset('val', transform=self.eval_transform)
        self.test_dataset = self.dataset.get_subset('test', transform=self.eval_transform)

        # self.input_shape = self.train_imgs.shape

        # self.train_dataset = TensorDataset(self.train_imgs, self.train_labels, self.tr_groups_tensor)
        # self.val_dataset = TensorDataset(self.val_imgs, self.val_labels, self.val_groups_tensor)
        # self.test_dataset = TensorDataset(self.test_imgs, self.test_labels, self.test_groups_tensor)
        self.train_vars_dataset = TensorDataset(self.train_dataset)

        g = torch.Generator()
        g.manual_seed(self.seed)

        # Create dataloaders
        self.trainloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, generator=g)
        self.trainloader_eval = DataLoader(self.train_dataset, batch_size=128, shuffle=False, generator=g)
        self.trainloader_vars = DataLoader(self.train_vars_dataset, batch_size=128, shuffle=False, generator=g)
        self.val_loader = DataLoader(self.val_dataset, batch_size=128, shuffle=False, generator=g)
        self.test_loader = DataLoader(self.test_dataset, batch_size=128, shuffle=False, generator=g)

    # def get_loaders(self):
    #     return self.train_loader, self.trainloader_eval, self.trainloader_vars, self.val_loader, self.test_loader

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


# class TensorDataset(Dataset):
#     def __init__(self, images_tensor, labels_tensor, group_tensor):
#         self.images_tensor = images_tensor
#         self.labels_tensor = labels_tensor
#         self.group_tensor = group_tensor

#     def __len__(self):
#         return len(self.labels_tensor)

#     def __getitem__(self, idx):
#         return self.images_tensor[idx], self.labels_tensor[idx], self.group_tensor[idx]

class TensorDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __getitem__(self, idx):
        img, label = self.original_dataset[idx][:2]  # Only keep img and label
        return img, label

    def __len__(self):
        return len(self.original_dataset)
