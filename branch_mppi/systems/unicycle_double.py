from typing import Tuple, Optional, List
from .nonlinear_system import NonlinerSystem
import jax.numpy as jnp
import jax
import numpy as np
import functools
import casadi as ca
from jax import tree_util
class UnicycleCentralized(NonlinerSystem):
    N_DIMS = 3 # x, y, theta
    N_CONTROLS = 2 # delta, v
    
    def __init__(
        self,
        nominal_params,
        dt: float = 0.1,
        controller_dt: Optional[float] = None,
    ):
        
        super().__init__(
            nominal_params, dt=dt, controller_dt=controller_dt,
        
        )
        self.lb = nominal_params['lb']
        self.ub = nominal_params['ub']
        self.num_agents  = nominal_params.get('num_agents', 2)
        self.grid = np.array([])

    def validate_params(self, params) -> bool:
        valid = True
        return valid

    @property
    def n_dims(self) -> int:
        return UnicycleCentralized.N_DIMS * self.num_agents

    @property
    def n_controls(self) -> int:
        return UnicycleCentralized.N_CONTROLS * self.num_agents

    @property
    def state_bounds(self) -> Tuple[jnp.array, jnp.array]:
        # lb = jnp.array([-50, -50, -jnp.inf, -50, -50, -jnp.inf])
        lb = jnp.array([-50, -50, -jnp.inf]*self.num_agents)
        # ub = jnp.array([ 50,  50,  jnp.inf, 50,  50,  jnp.inf])
        ub = jnp.array([ 50,  50,  jnp.inf]*self.num_agents)
        return (lb, ub)

    @property
    def control_bounds(self) -> Tuple[jnp.array, jnp.array]:
        # lb = jnp.array([-jnp.pi, -0.1])
        # ub = jnp.array([jnp.pi, 1.0])
        return (self.lb, self.ub)
        # return (lb, ub)


    def dynamics(self, state, control, t=0, dt=None, params=None):
        """
        simplified kinematic unicycle car dynamics
        """
        if params is None:
            params = self.nominal_params
        if dt is None:
           dt = self.dt 
        # x1, y1, theta1, x2, y2, theta2 = state
        # ct1 = np.cos(theta1)
        # st1 = np.sin(theta1)
        # ct2 = np.cos(theta2)
        # st2 = np.sin(theta2)

        # control = np.clip(control, self.control_bounds[0], self.control_bounds[1])
        # delta1, v1, delta2, v2 = control
        # dx1 = v1 * ct1
        # dy1 = v1 * st1
        # dtheta1 = delta1
        # dx2 = v2 * ct2
        # dy2 = v2 * st2
        # dtheta2 = delta2
        # next_state =np.clip(state + np.array([dx1, dy1, dtheta1, dx2, dy2, dtheta2])*dt, self.state_bounds[0], self.state_bounds[1])
        next_state = np.zeros_like(state)
        for i in range(self.num_agents):
            x, y, theta = state[3*i:3*i+3]
            ct = np.cos(theta)
            st = np.sin(theta)
            delta, v = control[2*i:2*i+2]
            dx = v * ct
            dy = v * st
            dtheta = delta
            next_state[3*i:3*i+3] = np.array([dx, dy, dtheta])
        next_state = np.clip(state + next_state*dt, self.state_bounds[0], self.state_bounds[1])
        return next_state

    @functools.partial(jax.jit, static_argnums=(0,))
    def jax_dynamics(self, state, control, t=0, dt=None, params=None):
        """
        Simplified kinematic unicycle car dynamics with JAX-compatible code.
        """
        if dt is None:
           dt = self.dt 
        if params is None:
            params = self.nominal_params
        dstate = self.ode(state, control, t, dt, params)
        next_state = jnp.clip(state + dstate*dt, self.state_bounds[0], self.state_bounds[1])    
        return next_state

    @functools.partial(jax.jit, static_argnums=(0,))
    def ode(self, state, control, t=0, dt=None, params=None):
        """
        Simplified kinematic unicycle car dynamics with JAX-compatible code.
        """
        if dt is None:
           dt = self.dt 
        if params is None:
            params = self.nominal_params
        dstate = jnp.zeros_like(state)
        for i in range(self.num_agents):
            x, y, theta = state[3*i:3*i+3]
            control = jnp.clip(control[2*i:2*i+2], self.control_bounds[0], self.control_bounds[1])
            delta, v = control
            dx = v * jnp.cos(theta)
            dy = v * jnp.sin(theta)
            dtheta = delta
            dstate = dstate.at[3*i:3*i+3].set(jnp.array([dx, dy, dtheta]))
        return dstate
    
    
    def cas_ode(self: NonlinerSystem, dt=None, params=None):
        """
        Simplified kinematic unicycle car dynamics with JAX-compatible code.
        """
        if dt is None:
           dt = self.dt 
        if params is None:
            params = self.nominal_params
        state = ca.MX.sym('state', 3,1)
        control = ca.MX.sym('control',2,1)
        # dxdt = ca.SX.sym('dxdt',3,1)
        dxdt = ca.MX.zeros(3,1)
        x = state[0]
        y = state[1]
        theta = state[2]
        # delta = control[0]
        # v = control[1]
        delta = ca.fmax(ca.fmin(control[0], 
                                self.control_bounds[1][0]), 
                                self.control_bounds[0][0])
        v = ca.fmax(ca.fmin(control[1], 
                                self.control_bounds[1][1]), 
                                self.control_bounds[0][1])
        dxdt[0] = v * ca.cos(theta)
        dxdt[1] = v * ca.sin(theta)
        dxdt[2] = delta

        return dxdt, state, control

    def safe_mask(self, state: jnp.array, control: jnp.array):
        '''
        returns if current state/control is safe
        args:
            state
            control
        returns:
            boolean
        '''
        pass
    

    def h_x(self, state: jnp.array, obs: np.array):
        delta = state[:2] - jnp.array(obs[:2])
        return jnp.vdot(delta, delta) - obs[2]


    @staticmethod
    @jax.jit
    def diff_flat_map(s, M,a, tf):
        pass
    @staticmethod
    def scannable_diff_flat_map(carry, s):
        pass

    @staticmethod
    @jax.jit
    def get_control_hist_scan(s_seq, M, a, tf):
        pass

    @staticmethod
    @jax.jit
    def get_control_hist(M,a,tf, s_seq):
        pass

def flatten_unicycle(obj):
    children = (obj.nominal_params,obj.dt,)
    aux_data = {}
    return children, aux_data

def unflatten_unicycle(aux_data, children):
    obj = UnicycleCentralized(children[0], children[1])
    return obj

tree_util.register_pytree_node(UnicycleCentralized, flatten_unicycle, unflatten_unicycle)