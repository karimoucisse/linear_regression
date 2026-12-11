import numpy as np

class MyLinearRegression():
	mean = 0.0
	std = 1.0
	is_trained = False
	thetas = np.zeros((2, 1))
	alpha=0.5
	max_iter=100

	def __init__(self, mean = 0.0, std = 1.0, is_trained = False,
	thethas =  np.zeros((2, 1)), alpha = 0.5, max_iter = 100):
		self.mean = mean
		self.std = std
		self.is_trained = is_trained
		self.thetas = thethas
		self.alpha= alpha
		self.max_iter= max_iter

	def predicts(self, x):
		X = self.__X(x)
		return X @ self.thetas

	def predict(self, x):
		x_norm =  self.__normalize(x)
		return (self.thetas[0] + self.thetas[1] * x_norm)[0]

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
		X = self.__X(x)
		new_thetas = self.thetas.astype(float)
		for _ in range(self.max_iter):
			new_thetas -= self.alpha * self.__gradient(X, y, new_thetas)
		self.thetas = new_thetas
		self.is_trained = True
		np.savez("model",
			mean = self.mean,
			std = self.std,
			is_trained = self.is_trained,
			thetas = self.thetas,
			alpha= self.alpha,
			max_iter=int(self.max_iter)
		)
		print("Training Finished Successfuly !")
		return new_thetas

