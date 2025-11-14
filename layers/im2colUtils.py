import numpy as np

def getIm2colIndices(inputShape, fieldHeight, fieldWidth, stride=1):
    """
    Gets the indices for the im2col operation.
    This is a helper function to create the 'view' of the input.
    """
    # Get input shape (N, C, H, W)
    N, C, H, W = inputShape
    
    # Calculate output shape
    outHeight = (H - fieldHeight) // stride + 1
    outWidth = (W - fieldWidth) // stride + 1

    # Create index arrays
    i0 = np.repeat(np.arange(fieldHeight), fieldWidth)
    i0 = np.tile(i0, C)
    
    i1 = stride * np.repeat(np.arange(outHeight), outWidth)
    
    j0 = np.tile(np.arange(fieldWidth), fieldHeight * C)
    
    j1 = stride * np.tile(np.arange(outWidth), outHeight)
    
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = np.repeat(np.arange(C), fieldHeight * fieldWidth).reshape(-1, 1)

    return (k, i, j)

def im2col(x, fieldHeight, fieldWidth, stride=1):
    """
    Performs the 'im2col' operation.
    Unrolls image patches into columns.
    Input x has shape (N, C, H, W)
    """
    # Get indices for the 'view'
    k, i, j = getIm2colIndices(x.shape, fieldHeight, fieldWidth, stride)
    
    # Create the column matrix
    cols = x[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(fieldHeight * fieldWidth * C, -1)
    return cols

def col2im(cols, xShape, fieldHeight, fieldWidth, stride=1):

    N, C, H, W = xShape
    outHeight = (H - fieldHeight) // stride + 1
    outWidth = (W - fieldWidth) // stride + 1
    
    cols = cols.reshape(C * fieldHeight * fieldWidth, outHeight * outWidth, N)
    cols = cols.transpose(2, 0, 1)

    # Create the image array to be filled
    img = np.zeros((N, C, H, W), dtype=cols.dtype)
    
    # Get indices for placing the values
    k, i, j = getIm2colIndices(xShape, fieldHeight, fieldWidth, stride)
    
    # Use np.add.at for efficient summation of overlapping regions
    np.add.at(img, (slice(None), k, i, j), cols)
    
    return img