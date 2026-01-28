import torch
from utils import clamp

def evaluate_train(model, opt, train_loader, eps=1e-9):
    """
    Returns list of residuals and logits during training (for binary classification with 2 logits and CrossEntropyLoss).
    """
    with torch.no_grad():
        model.eval()

        res_list = []
        logits_list = []
        for X, y, _ in train_loader:
            opt.zero_grad()
            logits = model(X.cuda())  # shape: [batch_size, 2]
            probs = torch.softmax(logits, dim=1)  # shape: [batch_size, 2]

            # Assume y is a class index tensor of shape [batch_size]
            y = y.cuda().long()

            # Get predicted class probabilities corresponding to true labels
            true_class_probs = probs[torch.arange(len(y)), y]

            residuals = true_class_probs - 1.0  # or just probs - y_one_hot if needed
            # print("\nIn loop residuals: ", residuals)
            residuals = clamp(1e-9, residuals)

            # res_list.extend(residuals.cpu().tolist())
            # logits_list.extend(logits.cpu().tolist())
            res_list.append(residuals.cpu())
            logits_list.append(logits.cpu())

        # res_list = torch.tensor(res_list)
        # logits_list = torch.tensor(logits_list)
        res_list = torch.cat(res_list)
        logits_list = torch.cat(logits_list)

    return res_list, logits_list

def get_loss(loader, model):
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    
    with torch.no_grad():
        for X, y, _ in loader:
            X, y = X.cuda(), y.cuda()
            y_hat = model(X) 
            loss = loss_fn(y_hat, y.long())
            total_loss += loss.item()
            
    return total_loss
