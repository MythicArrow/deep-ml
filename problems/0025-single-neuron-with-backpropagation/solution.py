import torch
import torch.nn as nn

def train_neuron(
    features: torch.Tensor, 
    labels: torch.Tensor, 
    initial_weights: torch.Tensor, 
    initial_bias: float, 
    learning_rate: float, 
    epochs: int
) -> tuple[list[float], float, list[float]]:
    
    # Ensure inputs are float tensors
    features = features.float()
    labels = labels.float()
    
    # Clone parameters and enable gradient tracking
    weights = initial_weights.clone().detach().float().requires_grad_(True)
    bias = torch.tensor(initial_bias, dtype=torch.float32, requires_grad=True)
    
    mse = nn.MSELoss()
    mse_values = []
    
    for _ in range(epochs):
        # 1. Forward pass (vectorized across all samples)
        z = features @ weights + bias
        predictions = torch.sigmoid(z)
        
        # 2. Compute loss
        loss = mse(predictions, labels)
        mse_values.append(round(loss.item(), 4))
        
        # 3. Backward pass (compute gradients)
        loss.backward()
        
        # 4. Update weights and bias using SGD
        with torch.no_grad():
            weights -= learning_rate * weights.grad
            bias -= learning_rate * bias.grad
            
            # 5. Reset gradients for the next epoch
            weights.grad.zero_()
            bias.grad.zero_()
            
    # Format outputs to standard Python floats rounded to 4 decimal places
    updated_weights = [round(w, 4) for w in weights.tolist()]
    updated_bias = round(bias.item(), 4)
    
    return updated_weights, updated_bias, mse_values
