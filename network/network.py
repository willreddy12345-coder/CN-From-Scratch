# network/network.py
import numpy as np
from .loss import categoricalCrossEntropy, categoricalCrossEntropyBackward, softmax

class Network:
    """
    The main Network class that orchestrates the layers.
    """
    def __init__(self):
        self.layers = []

    def addLayer(self, layer):
        """
        Adds a layer to the network.
        """
        self.layers.append(layer)

    def predict(self, inputData):

        output = inputData
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def train(self, xTrain, yTrain, epochs, learningRate):
 
        samples = len(xTrain)
        
        print(f"Starting training for {epochs} epochs...")
        print(samples)
        for i in range(epochs):
            epochLoss = 0
            
            for j in range(samples):
                
                
                # Get one sample
                sampleImage = xTrain[j]       
                trueLabelOneHot = yTrain[j] 
                
                sample = np.expand_dims(sampleImage, axis=0)
                
                trueLabel = np.expand_dims(trueLabelOneHot, axis=0)
                
                # Run the forward pass
                logits = self.predict(sample) # Shape: (1, 10)
                
                probabilities = softmax(logits)
                epochLoss += categoricalCrossEntropy(trueLabel, probabilities)

                
                # Start with the gradient from the loss function
                gradient = categoricalCrossEntropyBackward(trueLabel, probabilities)
                
                # Propagate the gradient backward through all layers
                for layer in reversed(self.layers):
                    gradient = layer.backward(gradient, learningRate)

            # --- End of Epoch ---
            epochLoss /= samples
            print(f"Epoch {i+1}/{epochs}, Average Loss: {epochLoss:.4f}")