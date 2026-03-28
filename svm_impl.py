#!/usr/bin/env python3
"""Support Vector Machine (linear, SGD)."""
import random
class LinearSVM:
    def __init__(self,n_features,C=1.0,lr=0.001):
        self.w=[0]*n_features;self.b=0;self.C=C;self.lr=lr
    def fit(self,X,y,epochs=1000):
        for _ in range(epochs):
            for xi,yi in zip(X,y):
                margin=yi*(sum(self.w[j]*xi[j] for j in range(len(self.w)))+self.b)
                if margin<1:
                    for j in range(len(self.w)):
                        self.w[j]-=self.lr*(self.w[j]-self.C*yi*xi[j])
                    self.b-=self.lr*(-self.C*yi)
                else:
                    for j in range(len(self.w)):
                        self.w[j]-=self.lr*self.w[j]
    def predict(self,x):
        return 1 if sum(self.w[j]*x[j] for j in range(len(self.w)))+self.b>=0 else -1
    def score(self,X,y):
        return sum(1 for xi,yi in zip(X,y) if self.predict(xi)==yi)/len(y)
if __name__=="__main__":
    random.seed(42)
    X=[[random.gauss(-2,1),random.gauss(-2,1)] for _ in range(50)]+[[random.gauss(2,1),random.gauss(2,1)] for _ in range(50)]
    y=[-1]*50+[1]*50
    svm=LinearSVM(2,C=1.0,lr=0.01);svm.fit(X,y,epochs=500)
    acc=svm.score(X,y)
    print(f"SVM: accuracy={acc:.2%}, w={[f'{x:.3f}' for x in svm.w]}, b={svm.b:.3f}")
    assert acc>0.9
    print("SVM OK")
