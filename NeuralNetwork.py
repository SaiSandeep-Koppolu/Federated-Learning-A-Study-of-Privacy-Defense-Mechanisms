import torch
import torch.nn as NeuralNetwork

class NNModel1(NeuralNetwork.Module):

    def __init__(self, input_dim: int): 
        super().__init__()
        self.net = NeuralNetwork.Sequential(
            NeuralNetwork.Linear(input_dim, 64),
            NeuralNetwork.ReLU(),
            NeuralNetwork.Linear(64, 32),
            NeuralNetwork.ReLU(),
            NeuralNetwork.Linear(32, 1),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
 
    def Get_Predicted_Probabilities(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

class NNModel2(NeuralNetwork.Module):

    def __init__(self, input_dim: int): 
        super().__init__()
        self.net = NeuralNetwork.Sequential(
            NeuralNetwork.Linear(input_dim, 128),
            NeuralNetwork.ReLU(),
            NeuralNetwork.Linear(128, 64),
            NeuralNetwork.ReLU(),
            NeuralNetwork.Linear(64, 1),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
 
    def Get_Predicted_Probabilities(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

class NNModel3(NeuralNetwork.Module):

    def __init__(self, input_dim: int): 
        super().__init__()
        self.net = NeuralNetwork.Sequential(
            NeuralNetwork.Linear(input_dim, 512),
            NeuralNetwork.ReLU(),
            NeuralNetwork.Linear(512, 256),
            NeuralNetwork.ReLU(),
            NeuralNetwork.Linear(256, 1),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
 
    def Get_Predicted_Probabilities(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))