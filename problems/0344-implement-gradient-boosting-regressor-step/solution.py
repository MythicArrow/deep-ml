import torch

def gradient_boosting_step(X, y, current_predictions, learning_rate=0.1) -> torch.Tensor:
    """
    Perform one step of gradient boosting regression using a decision stump.
    
    Args:
        X: Feature matrix (list of lists or Tensor), shape (n_samples, n_features)
        y: Target values (list or Tensor), shape (n_samples,)
        current_predictions: Current ensemble predictions (list or Tensor), shape (n_samples,)
        learning_rate: Learning rate for the update (default 0.1)
    
    Returns:
        torch.Tensor of updated predictions rounded to 4 decimal places
    """
    # Ensure inputs are float tensors
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32)
    preds_t = torch.as_tensor(current_predictions, dtype=torch.float32)
    
    n_samples, n_features = X_t.shape
    
    # 1. Compute pseudo-residuals
    residuals = y_t - preds_t
    
    # Default fallback if no valid split improves MSE
    overall_mean = torch.mean(residuals)
    best_stump_preds = torch.full_like(residuals, overall_mean)
    best_mse = torch.mean((residuals - overall_mean) ** 2)
    
    # 2. Search across all features and midpoint thresholds
    for feat_idx in range(n_features):
        col = X_t[:, feat_idx]
        unique_vals = torch.unique(col)  # torch.unique returns sorted unique values
        
        if unique_vals.numel() < 2:
            continue
            
        # Calculate midpoints between consecutive unique values
        thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
        
        for thresh in thresholds:
            left_mask = col <= thresh
            right_mask = ~left_mask
            
            left_residuals = residuals[left_mask]
            right_residuals = residuals[right_mask]
            
            left_mean = torch.mean(left_residuals)
            right_mean = torch.mean(right_residuals)
            
            # Compute total MSE for this split
            sse_left = torch.sum((left_residuals - left_mean) ** 2)
            sse_right = torch.sum((right_residuals - right_mean) ** 2)
            mse = (sse_left + sse_right) / n_samples
            
            if mse < best_mse:
                best_mse = mse
                best_stump_preds = torch.where(left_mask, left_mean, right_mean)
                
    # 3. Update predictions and round to 4 decimal places
    updated_predictions = preds_t + learning_rate * best_stump_preds
    return torch.round(updated_predictions, decimals=4)