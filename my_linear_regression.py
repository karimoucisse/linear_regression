import numpy as np
import matplotlib.pyplot as plt
class MyLinearRegression():
	mean = 0.0
	std = 1.0
	is_trained = False
	thetas = np.zeros((2, 1))
	alpha=0.5
	max_iter=100
	x = np.array([])
	y = np.array([])
	y_hat = np.array([])

	def __init__(self, mean = 0.0, std = 1.0, is_trained = False,
		thethas =  np.zeros((2, 1)), alpha = 0.5, max_iter = 1000, x = np.array([]), y = np.array([]) ,y_hat = np.array([])):
		self.mean = mean
		self.std = std
		self.is_trained = is_trained
		self.thetas = thethas
		self.alpha= alpha
		self.max_iter= max_iter
		self.x = x
		self.y = y
		self.y_hat = y_hat

	def predicts(self, x):
		X = self.__X(x)
		return X @ self.thetas

	def predict(self, x):
		x_norm =  self.__normalize(x)
		return float(self.thetas[0] + self.thetas[1] * x_norm)

	def __gradient(self, X, y, thetas):
		return X.T @ (X @ thetas - y) / len(X)

	def __normalize(self, x):
		# z-score algorithme
		return  (x - self.mean) / self.std

	def __X(self, x):
		x_norm = self.__normalize(x)
		return np.column_stack((np.ones(len(x)), x_norm))

	def training(self, x, y):
		self.mean = x.mean()
		self.std = x.std()
		self.x = x
		self.y = y
		X = self.__X(x)
		new_thetas = self.thetas.astype(float)
		for _ in range(self.max_iter):
			new_thetas -= self.alpha * self.__gradient(X, y, new_thetas)
		self.thetas = new_thetas
		self.is_trained = True
		self.y_hat = self.predicts(self.x)
		np.savez("model",
			mean = self.mean,
			std = self.std,
			is_trained = self.is_trained,
			thetas = self.thetas,
			alpha= self.alpha,
			max_iter=int(self.max_iter),
			x = self.x,
			y = self.y,
			y_hat = self.y_hat
		)
		print("Training Finished Successfuly !")
		return new_thetas

	def plot(self):
		plt.plot(self.x, self.y_hat, color="r")
		plt.scatter(self.x, self.y)
		plt.vlines(self.x, self.y, self.y_hat, linestyles ="dashed", color ="r")
		plt.show()

	def loss(self):
		l = (self.y - self.y_hat) ** 2
		return np.sum(l / (2* len(self.y)))

