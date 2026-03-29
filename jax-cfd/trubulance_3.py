import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray

import jax_cfd.base as cfd
import jax_cfd.base.grids as grids
import jax_cfd.spectral as spectral
from jax_cfd.spectral import utils
from jax_cfd.data import xarray_utils as xutils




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






u_list = []
v_list = []


vort2vel = utils.vorticity_to_velocity(grid)

for i in range(trajectory.shape[0]):
    u_hat, v_hat = vort2vel(trajectory[i])        # 频域速度
    u = jnp.fft.irfftn(u_hat, s=grid.shape).real  # 实空间 u
    v = jnp.fft.irfftn(v_hat, s=grid.shape).real  # 实空间 v
    u_list.append(u)
    v_list.append(v)

u_arr = jnp.stack(u_list)   # (time, nx, ny)
v_arr = jnp.stack(v_list)


vel_trajectory = (u_arr, v_arr)  # 没有额外标量量，所以直接是两个分量
time_array = jnp.arange(u_arr.shape[0]) * dt

ds = xutils.velocity_trajectory_to_xarray(
    vel_trajectory,
    grid=grid,
    time=np.array(time_array),
    attrs={'description': '2D Navier-Stokes velocity'}
)

ke_iso = xutils.isotropic_energy_spectrum(ds)




plt.figure(figsize=(6,4))
plt.loglog(ke_iso['k'], ke_iso, 'o-', label='Isotropic KE Spectrum')
plt.xlabel('Wavenumber k')
plt.ylabel('E(k)')
plt.grid(True, which='both', ls='--')
plt.legend()
plt.show()


