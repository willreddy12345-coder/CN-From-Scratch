class BaseLayer:

    def __init__(self):
        # We don't cache input/output here because each layer
        # needs to cache different things.
        pass

    def forward(self, inputData):

        raise NotImplementedError

    def backward(self, outputGradient, learningRate):

        raise NotImplementedError