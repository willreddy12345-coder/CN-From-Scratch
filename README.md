CNN From Scratch in Python

This is a complete, from-scratch implementation of a Convolutional Neural Network (CNN) in Python, using only NumPy for the core mathematical operations. The network is capable of being trained on the MNIST handwritten digit dataset and making predictions.

The primary goal of this project is to understand the inner workings of a CNN, including all forward and backward propagation steps, by building each layer from the ground up.

<img width="3999" height="1178" alt="image" src="https://github.com/user-attachments/assets/cdfaf58b-e092-40d3-b5c5-8ba40c906937" />

Features

Pure Python/NumPy: The entire network logic (layers, activation, loss) is built from scratch. TensorFlow is only used to download and load the MNIST dataset.

Fully Vectorized: The Conv2D layer is fully vectorized using the im2col (image-to-column) technique, making it dramatically faster than a naive loop-based implementation.

Complete Layer Set: Includes all the layers needed for a modern CNN:

Conv2D (Vectorized)

MaxPool2D

ReLU (Activation)

Flatten

Dense (Fully-Connected)

Full Backpropagation: All layers correctly implement the backward pass, allowing the network to learn.

camelCase Naming: The code is written using camelCase to match your preference.

Unoptimized Version Included: The trainUnoptimised.py file provides a reference for a "naive" (loop-based) Conv2D layer for learning and comparison.

Core Concept: Optimized vs. Unoptimized Convolution

You have two different convolution methods in this project, and understanding their difference is key.

1. The "Unoptimised" (Naive) Layer (in trainUnoptimised.py)

This is the slow, intuitive way to perform convolution. It uses a series of nested Python for loops to replicate the physical action of a kernel sliding over an image.

How it works:

# This is a conceptual example of a naive forward pass
for image in batch:
  for kernel in kernels:
    for row in image_rows:
      for col in image_cols:
        # 1. Get the 3x3 patch of the image
        patch = image[row:row+3, col:col+3]
        
        # 2. Perform a small dot product
        output[row, col] = np.sum(patch * kernel)


Pros: Very easy to read, debug, and understand. It's a direct translation of the textbook diagram.

Cons: Incredibly slow. Python for loops are extremely inefficient for numerical operations. This version can take hours to train.

2. The "Optimised" (Vectorized) Layer (in layers/conv.py)

This is the fast, non-obvious way that all modern deep learning frameworks use. It avoids for loops by using a matrix algebra trick called im2col (image-to-column).

How it works:

im2col: The entire input image is "unrolled" into a giant matrix. Each column of this new matrix is one of the 3x3 patches the kernel would have visited.

Kernel Matrix: All the kernels (e.g., 5 kernels, each 3x3=9) are flattened into another matrix of shape (5, 9).

The Magic: The entire convolution operation (all those thousands of loops) becomes one single, massive matrix multiplication in NumPy, which is executed in highly-optimized C code.
output = kernel_matrix @ image_column_matrix

Pros: Orders of magnitude faster. This is how neural networks are fast enough to be useful.

Cons: Much harder to understand the code. The im2col and col2im helper functions are complex.

Your main train.py script uses this fast, optimized version.

Project Structure

<img width="1038" height="485" alt="image" src="https://github.com/user-attachments/assets/fd4358fa-d4ed-44d3-923a-81cef018a490" />

How to Run This Project (Setup Guide)

This project has a complex setup. Follow these steps exactly.

Step 1: Install 64-bit Python

Download the 64-bit Windows Installer for the latest Python (e.g., Python 3.12) from python.org.

Run the installer. CRITICAL: On the first screen, you MUST check the box that says "Add python.exe to PATH".

Restart your computer.

Step 2: Install Microsoft C++ Redistributable

This is required by TensorFlow.

Download the 64-bit (x64) installer from the official Microsoft page.

Run the VC_redist.x64.exe installer.

RESTART YOUR COMPUTER AGAIN. This is not optional.

Step 3: Set Up the Project Environment

Open a new terminal (PowerShell or cmd) in your CNN From Scratch project folder.

Create the virtual environment:

python -m venv .venv


Activate the virtual environment:

# In PowerShell
.\.venv\Scripts\Activate.ps1


If you get a RED ERROR about running scripts is disabled:

Run this command: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

Type Y and press Enter.

Run .\.venv\Scripts\Activate.ps1 again.

Your prompt should now start with (.venv).

Step 4: Install Dependencies

Make sure your requirements.txt file contains only:

numpy
tensorflow


Install the packages:

pip install -r requirements.txt


Step 5: (If using VS Code) Select Interpreter

Press Ctrl+Shift+P and type Python: Select Interpreter.

Choose the interpreter that has ('.venv': venv) and .\.venv\Scripts\python.exe in its path.

If you still see yellow squiggly lines, press Ctrl+Shift+P and run Developer: Reload Window.

Step 6: Run the Network!

You are finally ready. Run the main training script:

python train.py
