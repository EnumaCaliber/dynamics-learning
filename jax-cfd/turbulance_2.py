import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray

import jax_cfd.base as cfd
import jax_cfd.base.grids as grids
import jax_cfd.spectral as spectral
from jax_cfd.spectral.utils import vorticity_to_velocity





viscosity = 1e-3
max_velocity = 7
grid = grids.Grid((256, 256), domain=((0, 2 * jnp.pi), (0, 2 * jnp.pi)))
dt = cfd.equations.stable_time_step(max_velocity, .5, viscosity, grid)

# setup step function using crank-nicolson runge-kutta order 4
smooth = True # use anti-aliasing


# **use predefined settings for Kolmogorov flow**
step_fn = spectral.time_stepping.crank_nicolson_rk4(
    spectral.equations.ForcedNavierStokes2D(viscosity, grid, smooth=True), dt)


# run the simulation up until time 25.0 but only save 10 frames for visualization
final_time = 25.0
outer_steps = 10
inner_steps = (final_time // dt) // 10

trajectory_fn = cfd.funcutils.trajectory(
    cfd.funcutils.repeated(step_fn, inner_steps), outer_steps)

# create an initial velocity field and compute the fft of the vorticity.
# the spectral code assumes an fft'd vorticity for an initial state
v0 = cfd.initial_conditions.filtered_velocity_field(jax.random.PRNGKey(42), grid, max_velocity, 4)
vorticity0 = cfd.finite_differences.curl_2d(v0).data
vorticity_hat0 = jnp.fft.rfftn(vorticity0)

_, trajectory = trajectory_fn(vorticity_hat0)


# transform the trajectory into real-space and wrap in xarray for plotting
spatial_coord = jnp.arange(grid.shape[0]) * 2 * jnp.pi / grid.shape[0] # same for x and y
coords = {
  'time': dt * jnp.arange(outer_steps) * inner_steps,
  'x': spatial_coord,
  'y': spatial_coord,
}
xarray.DataArray(
    jnp.fft.irfftn(trajectory, axes=(1,2)),
    dims=["time", "x", "y"], coords=coords).plot.imshow(
        col='time', col_wrap=5, cmap=sns.cm.icefire, robust=True)



plt.show()


velocity_solve = vorticity_to_velocity(grid)
uhat, vhat = velocity_solve(trajectory[5])




ux = jnp.fft.irfftn(uhat)
vy = jnp.fft.irfftn(vhat)





kx, ky  = grid.rfft_mesh()
div_hat = 1j * (kx * uhat + ky * vhat)
divergence = jnp.fft.irfftn(div_hat).real


def finite_diff_divergence_periodic(ux, vy, dx, dy):
    dudx = jnp.zeros_like(ux)
    dvdy = jnp.zeros_like(vy)


    dudx = dudx.at[1:-1, :].set((ux[2:, :] - ux[:-2, :]) / (2 * dx))
    dvdy = dvdy.at[:, 1:-1].set((vy[:, 2:] - vy[:, :-2]) / (2 * dy))


    dudx = dudx.at[0, :].set((ux[1, :] - ux[-1, :]) / (2 * dx))
    dudx = dudx.at[-1, :].set((ux[0, :] - ux[-2, :]) / (2 * dx))
    dvdy = dvdy.at[:, 0].set((vy[:, 1] - vy[:, -1]) / (2 * dy))
    dvdy = dvdy.at[:, -1].set((vy[:, 0] - vy[:, -2]) / (2 * dy))

    return dudx + dvdy

def finite_diff_divergence_simple(ux, vy, dx, dy):
    dudx = jnp.gradient(ux, dx, axis=0)
    dvdy = jnp.gradient(vy, dy, axis=1)
    return dudx + dvdy

# =======FDM ==========
dx = grid.step[0]
dy = grid.step[1]
div_jax_grad = finite_diff_divergence_simple(ux, vy, dx, dy)
div_periodic = finite_diff_divergence_periodic(ux, vy, dx, dy)
# =======FDM ==========

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))


ax1.imshow(divergence, cmap='RdBu_r', origin='lower')
ax1.set_title('x-velocity')


ax2.imshow(vy, cmap='RdBu_r', origin='lower')
ax2.set_title('y-velocity')

plt.show()
