# layers/conv.py
import numpy as np
from .baseLayer import BaseLayer
from .im2colUtils import im2col, col2im

class Conv2D(BaseLayer):

    def __init__(self, inputChannels, numKernels, kernelSize, stride=1):
        super().__init__()
        self.numKernels = numKernels
        self.kernelSize = kernelSize
        self.stride = stride
        self.inputChannels = inputChannels
        
        self.kernels = np.random.randn(numKernels, inputChannels, kernelSize, kernelSize) * 0.01
        self.biases = np.zeros((numKernels, 1))

    def forward(self, inputData):

        self.input = inputData
        N, C, H, W = inputData.shape
        
        # Calculate output dimensions
        hOut = (H - self.kernelSize) // self.stride + 1
        wOut = (W - self.kernelSize) // self.stride + 1
        
        # Perform im2col

        self.inputCol = im2col(
            self.input, 
            self.kernelSize, 
            self.kernelSize, 
            self.stride
        )
        
        # Reshape kernels into a matrix
        self.kernelsFlat = self.kernels.reshape(self.numKernels, -1)
        
        # Perform the main matrix multiplication
        output = (self.kernelsFlat @ self.inputCol) + self.biases
        
        # Reshape back to image format
        output = output.reshape(self.numKernels, hOut, wOut, N)
        
        # Transpose to (N, numKernels, outHeight, outWidth)
        self.output = output.transpose(3, 0, 1, 2)
        
        return self.output

    def backward(self, outputGradient, learningRate):
        # outputGradient shape: (N, numKernels, outHeight, outWidth)
        
        N, C, H, W = self.input.shape
        _, _, hOut, wOut = outputGradient.shape
        
        # Reshape output gradient
        outputGradFlat = outputGradient.transpose(1, 2, 3, 0).reshape(self.numKernels, -1)
        
        # Calculate gradient for biases (dE/dB)
        dBiases = np.sum(outputGradFlat, axis=1, keepdims=True)
        
        # Calculate gradient for kernels (dE/dK)
        dKernelsFlat = outputGradFlat @ self.inputCol.T
        
        # Reshape back to (num_kernels, C, k_h, k_w)
        dKernels = dKernelsFlat.reshape(self.kernels.shape)
        
        # Calculate gradient for input (dE/dX)
        dInputCol = self.kernelsFlat.T @ outputGradFlat
        
        # Perform col2im to fold gradients back into image shape
        dInput = col2im(
            dInputCol, 
            self.input.shape, 
            self.kernelSize, 
            self.kernelSize, 
            self.stride
        )

        # Update weights and biases
        self.kernels -= learningRate * dKernels / N
        self.biases -= learningRate * dBiases / N
        
        return dInput