import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from wilds.datasets.celebA_dataset import CelebADataset
import pandas as pd
import os

class CelebAAlt_Conf:
    def __init__(self, seed=0, batch_size=128, target_name='Receding_Hairline', confounder_name='Black_Hair'):
        # 1. Initialize dataset (this downloads the data if needed)
        self.dataset = CelebADataset(root_dir='data_resized', download=False)
        self.batch_size = batch_size
        self.seed = seed
   
        attr_path = os.path.join(self.dataset.data_dir, 'list_attr_celeba.csv')
        
        # Load all 40 attributes
        # CelebA uses -1 for 'No' and 1 for 'Yes'. We need to convert to 0 and 1.
        # all_attr = pd.read_csv(attr_path, delim_whitespace=True, header=1)
        all_attr = pd.read_csv(attr_path)
        all_attr.set_index(all_attr.columns[0], inplace=True)
        all_attr = (all_attr.replace(-1, 0)).astype(int)

        print(f"Swapping attributes -> Target: {target_name}, Confounder: {confounder_name}")

        # Get the columns for your chosen attributes
        try:
            new_targets = torch.tensor(all_attr[target_name].values)
            new_confounders = torch.tensor(all_attr[confounder_name].values)
        except KeyError:
            raise ValueError(f"Attribute not found. Available attributes:\n{list(all_attr.columns)}")

        # OVERWRITE the internal WILDS dataset arrays
        self.dataset._y_array = new_targets
     
        self.dataset._metadata_array[:, 0] = new_confounders
      
        self.y_array = self.dataset._y_array
        self.metadata_array = self.dataset._metadata_array
        self.n_classes = 2
        
        self.group_array = (self.y_array * 2 + new_confounders).long()
        self.n_groups = 4

        self.train_transform = self.get_transform(train=True, augment_data=False)
        self.eval_transform = self.get_transform(train=False, augment_data=False)

        # Subsets 
        # Note: WILDS uses fixed split indices (dataset.split_array). 
        # Since we only changed labels/groups, the train/val/test image assignments remain the same.
        self.train_dataset = self.dataset.get_subset('train', transform=self.train_transform)
        self.val_dataset = self.dataset.get_subset('val', transform=self.eval_transform)
        self.test_dataset = self.dataset.get_subset('test', transform=self.eval_transform)

        self.train_vars_dataset = TensorDataset(self.train_dataset)

        g = torch.Generator()
        g.manual_seed(self.seed)

        loader_kwargs = {
            'batch_size': self.batch_size,
            'num_workers': 4, # Adjusted for standard testing; set back to 12 if you have the cores
            'pin_memory': True,
            'generator': g
        }

        eval_kwargs = {
            'batch_size': 128, 
            'num_workers': 4, 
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
        # Base normalization
        stats = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        if train and augment_data:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*stats)
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(*stats)
            ])

class TensorDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __getitem__(self, idx):
        # WILDS __getitem__ returns (x, y, metadata)
        # We grab x and y
        img, label = self.original_dataset[idx][:2]
        return img, label

    def __len__(self):
        return len(self.original_dataset)

# # --- USAGE EXAMPLE ---
# if __name__ == "__main__":
#     # You can now pick any target/confounder pair
#     # Example: Predict if someone is wearing a Hat, confounded by Gender
#     data = CelebA(target_name='Wearing_Hat', confounder_name='Male')
    
#     # Verify it worked
#     x, y = next(iter(data.trainloader))
#     print(f"Batch loaded. Target: Wearing_Hat, Batch shape: {x.shape}")