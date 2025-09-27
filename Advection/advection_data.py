import numpy as np
import matplotlib.pyplot as plt

# Quadratic initial condition, with (a,k,b) the random parameters
class AdvectionQuad:
    def __init__(self, a, k, b):
        self.a = a
        self.k = k
        self.b = b

    def initial_condition(self, x):
        return self.a * x ** 2 + self.k * x + self.b

    def solve(self, x, t, c):
        return self.initial_condition(x - c * t)

# Cubic initial condition, with (a,k,b,d) the random parameters
class AdvectionCubic:
    def __init__(self, a, k, b, d):
        self.a = a
        self.k = k
        self.b = b
        self.d = d

    def initial_condition(self, x):
        return self.a * x ** 3 + self.k * x ** 2 + self.b * x + self.d

    def solve(self, x, t, c):
        return self.initial_condition(x - c * t)


# Sine initial condition, with (amplitude, k) the random parameters
class AdvectionSin:
    def __init__(self, amplitude, k, b):
        self.amplitude = amplitude
        self.k = k
        self.b = b

    def initial_condition(self, x):
        return self.amplitude * np.sin(self.k * x + self.b)

    def solve(self, x, t, c):
        # the analytical solution, u(x,t) = u0(x - ct)
        return self.initial_condition(x - c * t)


# Generating data for quadratic initial condition
def generator_Quad(N_train=3, N_test=2, nx=100, nt=50):
    N = N_train + N_test
    x = np.linspace(0, 1, nx); t = np.linspace(0, 1, nt)
    X, T = np.meshgrid(x, t)
    # Randomize parameters
    Param = np.random.rand(N, 4)
    all_u = []
    for i in range(N):
        c = 3
        a = 2 * Param[i,1] - 1 # [-0.5,0.5)
        k = 2 * Param[i,2] - 1 # [-0.6,0.4) 
        b = 2 * Param[i,3] - 1 # [-0.4,0.6)
        poly_solver = AdvectionQuad(a=a, k=k, b=b)
        u0 = poly_solver.initial_condition(x)
        U = poly_solver.solve(X.flatten(), T.flatten(), c).reshape(nt, nx)

        # # # Plotting the initial condition and solution
        # plt.figure(figsize=(10, 5))
        # plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.1, hspace=0.1)
        # plt.subplot(1, 2, 1)

        # plt.plot(x, u0)
        # plt.title('u(x,0)')
        # plt.xlabel('x')
        # plt.ylabel('u')

        # plt.subplot(1, 2, 2)
        # plt.imshow(U, origin='lower', aspect='auto', extent=[-2, 2, 0, 1])
        # plt.colorbar()
        # plt.title('u(x,t)')
        # plt.xlabel('x')
        # plt.ylabel('t')
        # plt.show()

        all_u.append(U)

    all_u = np.array(all_u) # (N,nt,nx)
    u_train = all_u[:N_train,:,:]
    u_test = all_u[-N_test:,:,:]

    np.savez("Advection_q.npz", x = x, t = t, u_train = u_train, u_test = u_test)

# Generating data for cubic initial condition
def generator_Cubic(N_train=3, N_test=2, nx=100, nt=50):
    N = N_train + N_test
    x = np.linspace(0, 1, nx); t = np.linspace(0, 1, nt)
    X, T = np.meshgrid(x, t)
    # Randomize parameters
    Param = np.random.rand(N, 5)
    all_u = []
    for i in range(N):
        c = 2
        a = Param[i,1] # [-1,1)
        k = Param[i,2] - 0.5 # [-0.6,0.4) 
        b = 1 * Param[i,3] - 0.5 # [-0.3,0.7)
        d = 0.5 # [-0.2,0.8)
        poly_solver = AdvectionCubic(a=a, k=k, b=b, d=d)
        u0 = poly_solver.initial_condition(x)
        U = poly_solver.solve(X.flatten(), T.flatten(), c).reshape(nt, nx)

        # plt.figure(figsize=(10, 5))
        # plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.1, hspace=0.1)
        # plt.subplot(1, 2, 1)

        # plt.plot(x, u0)
        # plt.title('u(x,0)')
        # plt.xlabel('x')
        # plt.ylabel('u')

        # plt.subplot(1, 2, 2)
        # plt.imshow(U, origin='lower', aspect='auto', extent=[-2, 2, 0, 1])
        # plt.colorbar()
        # plt.title('u(x,t)')
        # plt.xlabel('x')
        # plt.ylabel('t')
        # plt.show()

        all_u.append(U)

    all_u = np.array(all_u) # (N,nt,nx)
    u_train = all_u[:N_train,:,:]
    u_test = all_u[-N_test:,:,:]

    np.savez("Advection_c.npz", x = x, t = t, u_train = u_train, u_test = u_test)


# Generating data for sine initial condition
def generator_sin(N_train=3, N_test=2, nx=100, nt=50):
    N = N_train + N_test
    x = np.linspace(0, 1, nx); t = np.linspace(0, 1, nt)
    X, T = np.meshgrid(x, t)
    # Randomize parameters
    Param = np.random.rand(N, 4)

    all_u = []
    for i in range(N):
        c = 1
        a = Param[i,1] # [-0.5,0.5)
        k = 5 + 5 * Param[i,2] # [-0.6,0.4) 
        b = 2 * Param[i,3] - 1 # [-0.3,0.7)
        trig_solver = AdvectionSin(amplitude=a, k=k, b=b)
        u0 = trig_solver.initial_condition(x)
        U = trig_solver.solve(X.flatten(), T.flatten(), c).reshape(nt, nx)

        # plt.figure(figsize=(10, 5))
        # plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.1, hspace=0.1)
        
        # plt.subplot(1, 2, 1)
        # plt.plot(x, u0)
        # plt.title('u(x,0)')
        # plt.xlabel('x')
        # plt.ylabel('u')

        # plt.subplot(1, 2, 2)
        # plt.imshow(U, origin='lower', aspect='auto', extent=[0, 2 * np.pi, 0, 1])
        # plt.colorbar()
        # plt.title('u(x,t)')
        # plt.xlabel('x')
        # plt.ylabel('t')
        # plt.show()

        all_u.append(U)

    all_u = np.array(all_u) # (N,nt,nx)
    u_train = all_u[:N_train,:,:]
    u_test = all_u[-N_test:,:,:]

    np.savez("Advection_s.npz", x = x, t = t, u_train = u_train, u_test = u_test)


if __name__ == "__main__":
    # N_train = 2; N_test = 1
    N_train = 2000; N_test = 100
    generator_Quad(N_train=N_train, N_test=N_test)
    # generator_Cubic(N_train=N_train, N_test=N_test)
    # generator_sin(N_train=N_train, N_test=N_test)
    