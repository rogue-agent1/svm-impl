#!/usr/bin/env python3
"""svm_impl - Simplified linear SVM."""
import sys, random
class LinearSVM:
    def __init__(self, lr=0.001, lam=0.01, epochs=1000):
        self.lr=lr; self.lam=lam; self.epochs=epochs
    def fit(self, X, Y):
        n, d = len(X), len(X[0])
        self.w = [0.0]*d; self.b = 0.0
        for epoch in range(self.epochs):
            for x, y in zip(X, Y):
                margin = y * (sum(wi*xi for wi,xi in zip(self.w,x)) + self.b)
                if margin >= 1:
                    for j in range(d): self.w[j] -= self.lr * 2 * self.lam * self.w[j]
                else:
                    for j in range(d): self.w[j] -= self.lr * (2*self.lam*self.w[j] - y*x[j])
                    self.b -= self.lr * (-y)
    def predict(self, x):
        return 1 if sum(wi*xi for wi,xi in zip(self.w,x))+self.b > 0 else -1
if __name__=="__main__":
    random.seed(42)
    X = [[random.gauss(-2,1),random.gauss(-2,1)] for _ in range(50)] + [[random.gauss(2,1),random.gauss(2,1)] for _ in range(50)]
    Y = [-1]*50 + [1]*50
    svm = LinearSVM(); svm.fit(X, Y)
    correct = sum(1 for x,y in zip(X,Y) if svm.predict(x)==y)
    print(f"SVM Accuracy: {correct}/100 = {correct}%")
    print(f"Weights: [{svm.w[0]:.4f}, {svm.w[1]:.4f}], bias: {svm.b:.4f}")
