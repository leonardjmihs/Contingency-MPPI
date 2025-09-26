from casadi import sin, cos, MX, vertcat, atan, sign
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver, AcadosOcpIterates, AcadosSim, AcadosSimSolver
import casadi as ca
import numpy as np
from scipy.linalg import block_diag
import matplotlib.pyplot as plt
import os

# ---------------------------
# Helper: auto_xdot
# ---------------------------
def auto_xdot(model_x):
    """
        For a vector of scalar casadi state variables, generate a corresponding vector of {name}_dot casadi symbols.
    """
    xdot = ca.vertcat([])
    for i in range(model_x.size()[0]):
        xdot = ca.vertcat(xdot, ca.MX.sym(model_x[i].name() + "_dot"))
    return xdot

def get_symbol(symbol_vector, name):
    idx = get_symbol_idx(symbol_vector, name)
    if idx is None:
        return None
    elif isinstance(idx, tuple):
        return symbol_vector[idx[0]:idx[1]]
    else:
        return symbol_vector[idx]


def get_symbol_idx(symbol_vector, name):
    v_len = symbol_vector.size()[0]
    slice_start = 0
    for i in range(v_len):
        info = symbol_vector[slice_start:i + 1].info()
        if "slice" not in info:
            if symbol_vector[slice_start:i + 1].name() == name:
                return (slice_start, i + 1) if i != slice_start else i
            else:
                slice_start = i + 1
    return None

# ---------------------------
# Frenet (path-relative) bicycle model creator
# ---------------------------
def create_frenet_bike_model(constants=None, model_name="frenet_bike", num_sides=4):
    """
    Frenet frame bicycle-like kinematic model:
      states: [e_s, e_y, e_theta]  (longitudinal dev, lateral dev, heading error)
      controls: [delta, v]
    Model parameters (time-varying p) per node:
      p = [Xr, Yr, thetar, kappa, obs_A_flat (num_sides*2), obs_b (num_sides)]
    This allows the model to compute global X,Y from Frenet state and reference pose, then evaluate obstacle
    halfspaces A * [X;Y] - b <= 0 as time-varying constraints.
    """
    if constants is None:
        constants = {"L": 2.0}
    L = constants["L"]

    model = AcadosModel()
    model.name = model_name

    # States
    e_s = MX.sym("e_s")
    e_y = MX.sym("e_y")
    e_theta = MX.sym("e_theta")

    # Controls (steering, forward speed)
    delta = MX.sym("delta")
    v = MX.sym("v")

    # Parameters that will be set per-shooting-node:
    # reference pose and curvature
    Xr = MX.sym("Xr")
    Yr = MX.sym("Yr")
    thetar = MX.sym("thetar")
    kappa = MX.sym("kappa")

    # placeholders for obstacles (flattened)
    # We'll create these as symbols but their length depends on num_sides
    obs_A = MX.sym("obs_A", num_sides, 2)  # each row is [a_x, a_y]
    obs_b = MX.sym("obs_b", num_sides)

    # Pack parameters into a single vector parameter p that acados expects
    # Flatten obs_A then stack obs_b
    model.p = vertcat(Xr, Yr, thetar, kappa, ca.reshape(obs_A, -1, 1), obs_b)

    # states, inputs
    model.x = vertcat(e_s, e_y, e_theta)
    model.u = vertcat(delta, v)

    # initial guess x0
    model.x0 = np.array([0.0, 0.0, 0.0])

    # xdot
    model.xdot = auto_xdot(model.x)

    # Frenet dynamics (standard kinematic approximations):
    # dot{e_s} = v cos(e_theta) / (1 - kappa * e_y)
    # dot{e_y} = v sin(e_theta)
    # dot{e_theta} = v/L * tan(delta) - kappa * dot{e_s}
    e_s_dot = v * ca.cos(e_theta) / (1 - kappa * e_y)
    e_y_dot = v * ca.sin(e_theta)
    e_theta_dot = v * ca.tan(delta) / L - kappa * e_s_dot

    model.f_expl_expr = vertcat(e_s_dot, e_y_dot, e_theta_dot)
    model.f_impl_expr = model.xdot - model.f_expl_expr

    # Now define expressions for global X,Y from Frenet state and reference pose:
    # Approx mapping:
    # X = Xr + e_s * cos(thetar) - e_y * sin(thetar)
    # Y = Yr + e_s * sin(thetar) + e_y * cos(thetar)
    # (This is standard small-angle/local mapping)
    X_expr = Xr + e_s * ca.cos(thetar) - e_y * ca.sin(thetar)
    Y_expr = Yr + e_s * ca.sin(thetar) + e_y * ca.cos(thetar)

    # Create obstacle constraint vector (num_sides inequalities)
    # each: a_i^T [X;Y] - b_i <= 0  (we will provide obs_A and obs_b as part of p)
    # but we need to extract obs_A and obs_b from model.p symbolically
    # We created obs_A and obs_b symbolic above; use them directly
    # Build per-node obstacle constraints (as a vector)
    h_obs = ca.vertcat(*[ obs_A[i, 0] * X_expr + obs_A[i, 1] * Y_expr - obs_b[i] for i in range(num_sides) ])

    # Expose obstacle constraints as model.con_h_expr (applies to all shooting nodes)
    model.con_h_expr = h_obs
    # Terminal constraints same (we'll set dims.nh and dims.nh_e to num_sides)
    model.con_h_expr_e = h_obs

    return model

# ---------------------------
# OCP creator using the Frenet model
# ---------------------------
def create_car_trajectory_solver(lbu, ubu, N=50, Tf=2.0, num_sides=4):
    """
    Create an ACADOS solver using the Frenet (path-relative) bicycle model.
    The solver expects per-node parameters p containing:
      p = [Xr, Yr, thetar, kappa, (obs_A flattened length num_sides*2), (obs_b length num_sides)]
    """
    model = create_frenet_bike_model(num_sides=num_sides)

    # Build ocp and copy model pieces into model_ac (this pattern was in your original code)
    ocp = AcadosOcp()
    model_ac = AcadosModel()
    model_ac.f_impl_expr = model.f_impl_expr
    model_ac.f_expl_expr = model.f_expl_expr
    model_ac.x = model.x
    model_ac.xdot = model.xdot
    model_ac.u = model.u
    model_ac.z = model.z
    model_ac.p = model.p
    model_ac.name = model.name
    model_ac.con_h_expr = model.con_h_expr
    model_ac.con_h_expr_e = model.con_h_expr_e
    ocp.model = model_ac

    # Dimensions
    nx = model.x.size()[0]
    nu = model.u.size()[0]

    ocp.dims.N = N
    ocp.dims.nh = num_sides
    ocp.dims.nh_e = num_sides

    # Time step and horizon
    ocp.solver_options.tf = Tf
    if Tf is None:
        dt = 0.1
    else:
        dt = Tf / N

    # Cost
    Q = np.diag([10.0, 10.0, 0.01])   # weights on [e_s, e_y, e_theta]
    R = np.diag([0.1, 0.1])           # weights on [delta, v]

    ocp.cost.cost_type = 'LINEAR_LS'
    ocp.cost.cost_type_e = 'LINEAR_LS'

    ny = nx + nu
    ocp.cost.yref = np.zeros(ny)
    ocp.cost.W = np.block([[Q, np.zeros((nx, nu))],
                           [np.zeros((nu, nx)), R]])

    ocp.cost.Vx = np.zeros((ny, nx))
    ocp.cost.Vx[:nx, :nx] = np.eye(nx)
    Vu = np.zeros((ny, nu))
    Vu[nx:, :nu] = np.eye(nu)
    ocp.cost.Vu = Vu

    # Terminal cost
    ocp.cost.W_e = Q * 2.0
    ocp.cost.Vx_e = np.eye(nx)
    ocp.cost.yref_e = np.zeros((nx, ))

    # Initial state constraints
    ocp.constraints.x0 = model.x0

    # Control bounds
    ocp.constraints.lbu = lbu
    ocp.constraints.ubu = ubu
    ocp.constraints.idxbu = np.arange(nu)

    # Solver options (kept similar to your original choices)
    ocp.solver_options.integrator_type = "ERK"
    ocp.solver_options.tf = Tf
    ocp.solver_options.sim_method_num_stages = 4
    ocp.solver_options.sim_method_num_steps = 1

    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.qp_solver_cond_N = max(1, int(N/10))
    ocp.solver_options.nlp_solver_type = "SQP"
    ocp.solver_options.tol = 1e-3

    # Create solver
    solver = AcadosOcpSolver(ocp)

    return solver

# ---------------------------
# helper: convert global reference trajectory into per-node p and frenet state reference
# ---------------------------
def compute_reference_parameters_and_frenet_refs(x_ref_global, num_sides, obs_A_traj=None, obs_b_traj=None):
    """
    x_ref_global: (N+1, 3) array of [X, Y, theta] sampled along the nominal path.
    obs_A_traj: optional (N+1, num_sides, 2)
    obs_b_traj: optional (N+1, num_sides)
    Returns:
      p_list: list length N+1 of parameter vectors p to pass to solver.set(i, 'p', p)
      x_ref_frenet: (N+1, 3) array of frenet reference states [e_s, e_y, e_theta]
                   (we set e_s = 0 for reference at each node, but we compute cumulative s along the ref path and set e_s to 0
                    because the reference path defines s position implicitly; the MPC will correct e_s)
    Note: we compute e_s/e_y relative to the sampled reference point at same index.
    """
    Np1 = x_ref_global.shape[0]
    # compute cumulative arc-length s_ref
    diffs = np.diff(x_ref_global[:, :2], axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    s_ref = np.concatenate([[0.0], np.cumsum(seg_lengths)])

    p_list = []
    x_ref_frenet = np.zeros((Np1, 3))

    # For curvature, a simple finite-difference estimate from the path heading:
    headings = x_ref_global[:, 2]
    # unwrap
    headings_unwrapped = np.unwrap(headings)
    # curvature approx: kappa = dtheta/ds
    dtheta = np.gradient(headings_unwrapped)
    ds = np.gradient(s_ref)
    # avoid divide by zero
    kappa = dtheta / (ds + 1e-9)

    for i in range(Np1):
        Xr, Yr, thetar = x_ref_global[i]
        kr = float(kappa[i])

        # compute deviation delta = [X - Xr, Y - Yr] relative to node's reference (should be zero for the reference itself)
        # we assume the provided x_ref_global is the desired reference pose: so e_s,e_y are 0 for the reference.
        # But if a different desired state is provided (e.g. you want the optimizer to chase a shifted target), you can adapt here.
        # For robustness, compute e_theta as theta - thetar, but for pure reference it's zero.
        e_s = 0.0
        e_y = 0.0
        e_theta = 0.0

        # pack p: [Xr, Yr, thetar, kappa, obs_A_flat (num_sides*2), obs_b (num_sides)]
        if obs_A_traj is None or obs_b_traj is None:
            obs_A_flat = np.zeros(num_sides * 2)
            obs_b = np.zeros(num_sides)
        else:
            obs_A_flat = obs_A_traj[i].reshape(-1)
            obs_b = obs_b_traj[i].reshape(-1)

        pvec = np.concatenate([[Xr, Yr, thetar, kr], obs_A_flat, obs_b])
        p_list.append(pvec)

        x_ref_frenet[i, :] = np.array([e_s, e_y, e_theta])

    return p_list, x_ref_frenet

# ---------------------------
# Solve trajectory with solver: sets x0, yref, p per node, etc.
# ---------------------------
def solve_trajectory(solver, x0_global, x_ref_global=None, obs_A=None, obs_b=None):
    """
    solver: acados solver created by create_car_trajectory_solver
    x0_global: initial state in global frame [X, Y, theta]
    x_ref_global: (N+1,3) array of reference global poses for each node
    obs_A, obs_b: optional time-varying obstacles arrays of shape (N+1, num_sides, 2) and (N+1, num_sides)
    """
    N = solver.acados_ocp.dims.N
    num_sides = solver.acados_ocp.dims.nh

    # First convert the initial global state into frenet initial state relative to the first reference node
    if x_ref_global is None:
        raise ValueError("x_ref_global (pose reference along path) must be provided")

    # compute parameter vectors and frenet refs
    p_list, x_ref_frenet = compute_reference_parameters_and_frenet_refs(x_ref_global, num_sides, obs_A_traj=obs_A, obs_b_traj=obs_b)

    # Convert x0_global to frenet relative to reference at node 0:
    Xr0, Yr0, thetar0 = x_ref_global[0]
    dx = x0_global[0] - Xr0
    dy = x0_global[1] - Yr0
    # longitudinal (along tangent)
    e_s0 = dx * np.cos(thetar0) + dy * np.sin(thetar0)
    # lateral (positive is to left of path if using [-sin, cos] basis)
    e_y0 = -dx * np.sin(thetar0) + dy * np.cos(thetar0)
    e_theta0 = x0_global[2] - thetar0
    x0_frenet = np.array([e_s0, e_y0, e_theta0])

    # set initial state constraint (in frenet states)
    solver.constraints_set(0, 'lbx', x0_frenet)
    solver.constraints_set(0, 'ubx', x0_frenet)

    # set per-node parameters p and references yref
    for i in range(N):
        # set parameter vector p for node i
        solver.set(i, 'p', p_list[i])
        # set reference: yref = [x_ref_frenet[i], zeros(nu)]
        yref_i = np.concatenate([x_ref_frenet[i], np.zeros(solver.acados_ocp.dims.nu)])
        solver.set(i, 'yref', yref_i)
        # (optionally) set initial guess x (in frenet) and u
        solver.set(i, 'x', x_ref_frenet[i])
        solver.set(i, 'u', np.array([0.0, 0.5]))

    # terminal node
    solver.set(N, 'p', p_list[N])
    solver.set(N, 'yref', x_ref_frenet[N])
    solver.set(N, 'x', x_ref_frenet[N])

    # Now solve
    status = solver.solve()
    if status != 0:
        print(f"Warning: solver returned status {status}")
        solver.print_statistics()

    # retrieve solution in frenet coordinates
    x_opt_frenet = np.array([solver.get(i, 'x') for i in range(N + 1)])
    u_opt = np.array([solver.get(i, 'u') for i in range(N)])

    # Map frenet solution back to global coordinates using p_list
    x_opt_global = np.zeros_like(x_opt_frenet)
    for i in range(N + 1):
        e_s_i, e_y_i, e_theta_i = x_opt_frenet[i]
        # retrieve Xr,Yr,thetar from p_list
        p = p_list[i]
        Xr = p[0]; Yr = p[1]; thetar = p[2]
        Xg = Xr + e_s_i * np.cos(thetar) - e_y_i * np.sin(thetar)
        Yg = Yr + e_s_i * np.sin(thetar) + e_y_i * np.cos(thetar)
        theta_g = thetar + e_theta_i
        x_opt_global[i, :] = np.array([Xg, Yg, theta_g])

    return x_opt_global, u_opt, x_opt_frenet

# ---------------------------
# Sim helpers (keep similar to your code)
# ---------------------------
def generate_car_sim(model, code_export_dir, time_step=0.001, num_stages=1, num_steps=1):
    sim = AcadosSim()
    sim.model = model

    sim.solver_options.T = time_step
    sim.solver_options.integrator_type = "ERK"
    sim.solver_options.num_stages = num_stages
    sim.solver_options.num_steps = num_steps
    sim.code_export_directory = code_export_dir

    return AcadosSimSolver(sim, json_file=os.path.join(sim.code_export_directory, "acados_sim.json"))

def sim_car(model, x0, u, tf):
    N = len(u)
    dt = tf/N
    sim_dt = 0.01
    sim_solver = generate_car_sim(model, "/tmp/generated", time_step=sim_dt, num_stages=1, num_steps=1)
    times = np.linspace(0, tf, N+1)
    sim_solver.set("u", np.array([0.0, 1.0]))
    sim_solver.set("x", x0)
    def step(sim_solver, u):
        sim_solver.set("x", sim_solver.get("x"))
        sim_solver.set("u", u)
        sim_solver.solve()
    x_traj = []

    for i in range(int(tf/sim_dt)):
        t = int(i*sim_dt/dt)
        x0 = sim_solver.simulate(x=x0, u=u[t])
        x_traj.append(sim_solver.get("x"))
    return x_traj

# ---------------------------
# Example main using the new model & solver
# ---------------------------
def main():
    import time
    # create solver
    lbu = np.array([-np.pi/4, -1.0])
    ubu = np.array([np.pi/4, 1.0])
    N = 25
    Tf = 5.0
    num_sides = 4

    solver = create_car_trajectory_solver(lbu, ubu, N=N, Tf=Tf, num_sides=num_sides)

    # initial global state
    x0 = np.zeros(3)
    x0[0] = 2.0
    x0[1] = 3.0
    x0[2] = 0.0

    # reference global poses: sample a path (X, Y, theta)
    x_ref = np.ones((N+1, 3))
    x_ref[:, 0] = 2 + np.linspace(0, 10, N+1)
    x_ref[:, 1] = 3 + 0.5 * np.sin(np.linspace(0, np.pi, N+1))
    heading = np.arctan2(np.gradient(x_ref[:, 1]), np.gradient(x_ref[:, 0]))
    x_ref[:, 2] = heading

    # obstacles (same moving corridor you used)
    obs_A = np.zeros((N+1, num_sides, 2))
    obs_b = np.zeros((N+1, num_sides))
    for i in range(N+1):
        progress = i / N
        width = 2.0 - 1.5 * progress
        # Left wall (y >= -width/2) -> -y <= width/2 -> A=[0,-1], b=-width/2  (as in your original)
        obs_A[i, 0, :] = [0, -1]
        obs_b[i, 0] = -width / 2
        # Right wall (y <= width/2) -> A=[0,1], b=width/2
        obs_A[i, 1, :] = [0, 1]
        obs_b[i, 1] = width / 2
        # Front wall (x <= 12) -> A=[1,0], b=12
        obs_A[i, 2, :] = [1, 0]
        obs_b[i, 2] = 12
        # Back wall (x >= -1) -> -x <= 1 -> A=[-1,0], b=1
        obs_A[i, 3, :] = [-1, 0]
        obs_b[i, 3] = 1

    # Solve
    start_time = time.time()
    x_opt_global, u_opt, x_opt_frenet = solve_trajectory(solver, x0, x_ref_global=x_ref, obs_A=obs_A, obs_b=obs_b)
    end_time = time.time()
    print("Time taken:", end_time - start_time)
    print("Final global position:", x_opt_global[-1, :2])

    # Plot results
    plt.figure()
    plt.plot(x_opt_global[:, 0], x_opt_global[:, 1], label='Optimized Path (global)')
    plt.plot(x_ref[:, 0], x_ref[:, 1], 'r--', label='Reference Path (global)')
    plt.legend()
    plt.axis('equal')
    plt.show()

if __name__ == "__main__":
    main()
