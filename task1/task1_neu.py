import numpy as np
import matplotlib.pyplot as plt

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    z = np.array(z)
    e = np.exp(z)
    total = np.sum(e)
    return e / total

def mse(target, pred):
    error = target - pred
    return np.mean(error ** 2)

def cross_entropy(target, pred):
    # small number so we never take log of 0
    pred = np.clip(pred, 1e-7, 1 - 1e-7)
    part1 = target * np.log(pred)
    part2 = (1 - target) * np.log(1 - pred)
    return -np.mean(part1 + part2)

print("softmax([2.0, 1.0, 0.1]) =", np.round(softmax([2.0, 1.0, 0.1]), 3))
print("mse test:", mse(np.array([1, 0]), np.array([0.9, 0.2])))
print("cross entropy test:", cross_entropy(np.array([1, 0]), np.array([0.9, 0.2])))
print()

def train(lr):
    np.random.seed(1)
    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))
    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))
    losses = []
    for epoch in range(5000):
        # forward pass
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        loss = cross_entropy(y, a2)
        losses.append(loss)

        # backward pass
        dz2 = (a2 - y) / 4
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        # gradient descent update
        W1 = W1 - lr * dW1
        b1 = b1 - lr * db1
        W2 = W2 - lr * dW2
        b2 = b2 - lr * db2

    return losses, a2

losses, preds = train(0.5)
print("lr 0.5 final loss:", losses[-1])
print("XOR predictions after training:", np.round(preds.flatten(), 2))
print()

slow, slowpreds = train(0.01)
print("lr 0.01 final loss:", slow[-1])
print("lr 0.01 predictions:", np.round(slowpreds.flatten(), 2))
print()

big, bigpreds = train(5)
print("lr 5 final loss:", big[-1])
print("lr 5 predictions:", np.round(bigpreds.flatten(), 2))
print()

plt.plot(losses, label="lr 0.5")
plt.plot(slow, label="lr 0.01 (slow)")
plt.plot(big, label="lr 5 (diverges)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("XOR loss curve")
plt.legend()
plt.savefig("loss_curve.png")
print("Loss curve saved as loss_curve.png")
plt.show()