import torch
from torch.utils.data import Dataset, DataLoader
from wilds import get_dataset

"""
Full data wrapper for OGB-MolPCBA using the correct scaffold information for
domain/group identification, as specified by the WILDS benchmark.
"""

class MolPCBADatasetWrapper:
    def __init__(self, device, seed=0, batch_size=128, task_index=0):
        """
        
        PLEASE DOUBLE CHECK BATCH_SIZE!!!!!!!!!!!!
        
        """
        self.dataset = get_dataset(dataset='ogb-molpcba', download=True) # set to false after download
        self.batch_size = batch_size
        self.seed = seed
        self.task_index = task_index


        y_tensor = self.dataset.y_array
        self.y_array = torch.nan_to_num(y_tensor[:, self.task_index]).long()
        self.n_classes = 2

        scaffold_field_idx = self.dataset.metadata_fields.index('scaffold')

        scaffolds = self.dataset.metadata_array[:, scaffold_field_idx]
        
 
        self.group_array = scaffolds.long()

        self.split_array = self.dataset.split_array
        self.split_dict = self.dataset.split_dict

        # 5. Get data subsets
        self.train_dataset = self.dataset.get_subset('train')
        self.val_dataset = self.dataset.get_subset('val')
        self.test_dataset = self.dataset.get_subset('test')
        
        self.train_vars_dataset = TensorDataset(self.train_dataset)

        g = torch.Generator()
        g.manual_seed(self.seed)
        eval_batch_size = batch_size * 2

        self.trainloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, generator=g)
        self.trainloader_eval = DataLoader(self.train_dataset, batch_size=eval_batch_size, shuffle=False, generator=g)
        self.trainloader_vars = DataLoader(self.train_vars_dataset, batch_size=eval_batch_size, shuffle=False, generator=g)
        self.val_loader = DataLoader(self.val_dataset, batch_size=eval_batch_size, shuffle=False, generator=g)
        self.test_loader = DataLoader(self.test_dataset, batch_size=eval_batch_size, shuffle=False, generator=g)

        print(f"Total unique scaffolds (groups) found: {len(torch.unique(self.group_array))}")


# Your specified TensorDataset class
class TensorDataset(Dataset):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __getitem__(self, idx):
        # original_dataset[idx] returns (x, y, metadata)
        # Slicing with [:2] correctly selects x and y
        img, label = self.original_dataset[idx][:2]
        return img, label

    def __len__(self):
        return len(self.original_dataset)