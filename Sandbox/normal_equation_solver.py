import numpy as np
import sklearn as skl
import matplotlib.pyplot as plt


class NormalEquationSolver:
    def __init__(self):
        self._input_samps, self._output_samps = skl.datasets.make_regression(n_samples=100, n_features=1,
                                                                             n_informative=1, noise=10)

        self._test_samps = np.array([[1], [4]])

    @staticmethod
    def linear_regression_normal_equation(x: np.ndarray, y: np.ndarray):
        # x: N x M
        # y: N x 1
        # theta = (xtx)-1 xt y
        x_t = np.transpose(x)
        x_t_x = np.dot(x_t, x)
        x_t_y = np.dot(x_t, y)
        try:
            # matrix inversion: ax = b -> x =  a^-1 b
            return np.linalg.solve(x_t_x, x_t_y)
        except np.linalg.LinAlgError:
            return None

    def calc_params(self):
        # add bias term to x
        x = np.c_[np.ones((self._input_samps.shape[0], 1)), self._input_samps]
        theta = self.linear_regression_normal_equation(x, self._output_samps)
        return theta if theta is not None else print('No solution found')

    @staticmethod
    def evaluate_model(x, theta):
        samps_with_bias = np.c_[np.ones((x.shape[0], 1)), x]
        return np.dot(samps_with_bias, theta)

    def plot_results(self, theta):
        plt.figure(figsize=(10,6))
        plt.scatter(self._input_samps, self._output_samps, color='blue', label='Data Points')
        plt.plot(self._input_samps, self.evaluate_model(self._input_samps, theta), color='red',
                 label='Regression Line')
        plt.scatter(self._test_samps, self.evaluate_model(self._test_samps, theta), color='green', marker='x',
                    label='Predictions')
        plt.title('Linear Regression using Normal Equation')
        plt.xlabel('Feature (X)')
        plt.ylabel('Target (y)')
        plt.legend()
        plt.grid()
        plt.show()


if __name__ == '__main__':
    nes = NormalEquationSolver()
    params = nes.calc_params()
    nes.plot_results(params)
    x = 5
