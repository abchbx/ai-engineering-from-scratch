class Perceptron:
    def __init__(self, lr=0.1, epochs=10):
        self.lr, self.epochs = lr, epochs
        self.w, self.b = [0.0, 0.0], 0.0

    def predict(self, x):
        return 1 if self.w[0]*x[0] + self.w[1]*x[1] + self.b >= 0 else 0

    def fit(self, X, y):
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                self.w[0] += self.lr * (yi - self.predict(xi)) * xi[0]
                self.w[1] += self.lr * (yi - self.predict(xi)) * xi[1]
                self.b    += self.lr * (yi - self.predict(xi))

if __name__ == "__main__":
    p = Perceptron()
    p.fit([[0,0],[0,1],[1,0],[1,1]], [0,0,0,1])   # AND 门
    print([[x, p.predict(x)] for x in [[0,0],[0,1],[1,0],[1,1]]])
