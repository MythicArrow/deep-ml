import torch


def activation_derivatives(x: float) -> dict[str, float]:
  """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x using PyTorch autograd.
    """
  # Create separate floating-point tensors for each activation to prevent gradient accumulation
  x_sig = torch.tensor(float(x), requires_grad=True)
  x_tanh = torch.tensor(float(x), requires_grad=True)
  x_relu = torch.tensor(float(x), requires_grad=True)

  # Apply activation functions
  sigmoid = torch.sigmoid(x_sig)
  tanh = torch.tanh(x_tanh)
  relu = torch.relu(x_relu)

  # Compute gradients via backpropagation
  sigmoid.backward()
  tanh.backward()
  relu.backward()

  # Extract the scalar float values from .grad
  return {
      "sigmoid": x_sig.grad.item(),
      "tanh": x_tanh.grad.item(),
      "relu": x_relu.grad.item(),
  }

    
