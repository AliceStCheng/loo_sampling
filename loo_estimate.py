import copy
import numpy as np
from laplace import Laplace
from laplace.curvature import AsdlGGN
import torch
from torch.utils.data import DataLoader
from torch.func import jacrev, vmap
import torch.nn.functional as F


def get_prediction_vars(net, trainloader_vars, weight_decay, nc=2, version='kfac', device='cuda'):
    if version == 'kfac':
        hessian_structure = 'kron'
    elif version == 'diag':
        hessian_structure = 'diag'
    laplace_object = Laplace(
        net, 'classification',
        subset_of_weights='last_layer',
        hessian_structure=hessian_structure,
        prior_precision=weight_decay,
        backend=AsdlGGN)

    torch.cuda.empty_cache()    
    laplace_object.fit(trainloader_vars)

    fvars = np.empty(shape=(0, nc))
    for inputs, _ in trainloader_vars:
        inputs = inputs.to(device)
        _, fvar = laplace_object._glm_predictive_distribution(inputs)
        fvars = np.vstack((fvars, np.diagonal(fvar.cpu().numpy(), axis1=1, axis2=2)))

    del laplace_object
    torch.cuda.empty_cache()
    return fvars#.tolist()
    

def get_estimated_nll(residuals, vars, logits, all_targets, device, eps=1e-9):
    true_class_variance = vars[torch.arange(len(all_targets)), all_targets]
    sensitivities = residuals * true_class_variance
    
    logits_perturbed = logits.clone()
    logits_perturbed[torch.arange(len(logits)), all_targets] += sensitivities

    probs_perturbed = torch.softmax(logits_perturbed, dim=1)

    # Get probability for the true class
    true_class_probs = probs_perturbed[torch.arange(len(all_targets)), all_targets]

    # Compute estimated NLL
    estimated_nll = -torch.log(true_class_probs.clamp(min=eps))
    if len(estimated_nll) == 1:
        estimated_nll = estimated_nll[0]
    # Delete tensors to free up memory
    del probs_perturbed, sensitivities, logits_perturbed
    return estimated_nll

