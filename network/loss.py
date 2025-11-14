import numpy as np

def softmax(logits):

    # Subtract max logit for numerical stability
    exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)

def categoricalCrossEntropy(yTrueOneHot, yPredProbs):

    samples = yTrueOneHot.shape[0]
    # Compute CCE loss
    loss = -np.sum(yTrueOneHot * np.log(yPredProbs + 1e-9)) / samples
    return loss

def categoricalCrossEntropyBackward(yTrueOneHot, yPredProbs):

    samples = yTrueOneHot.shape[0]
    # The gradient is predictions - true labels
    gradient = (yPredProbs - yTrueOneHot) / samples
    return gradient