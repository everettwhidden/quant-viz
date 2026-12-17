import torch


def my_forward(x, W1, b1, W2, b2 ):
    x = x.flatten(1)
    #print(x.shape)
    h = x @ W1.T + b1
    #print(h.shape)
    h = h * (h > 0)
    logits = h @ W2.T + b2
    #print(logits.shape)
    return logits

def my_forward_int(x, q1, s1, b1, q2, s2, b2):
    x = x.flatten(1)
    h = s1 * (x @ q1.float().T) + b1
    h = h * (h > 0)
    logits = s2 * (h @ q2.float().T) + b2
    return logits
