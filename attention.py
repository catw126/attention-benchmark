import numpy as np

def softmax(x):
    #learn how softmax works mathematically
    #raise e to the power of the values, add to total, then divide to create probabilities that add to 1
    x = x - x.max(axis = -1, keepdims = True) #incase x values are very large, prevents overflow, axis = -1 means work across columns (last dimension, same as 1 in 2D)
    e = np.exp(x)
    return e / e.sum(axis = -1, keepdims = True)

if __name__ == "__main__":
    print(softmax(np.array([1.0, 2.0, 3.0])))
    print(softmax(np.array([2.0, 4.0, 6.0])))