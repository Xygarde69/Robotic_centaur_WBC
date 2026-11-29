"""mjlab's native viewer with the per-term reward plots removed.

The stock viewer toggles reward plots with P. While shown they read every reward term
back from the GPU one by one and wait on the render thread each frame, which drops play
to single-digit FPS. Here the plots are never built and P does nothing.

On hybrid-GPU laptops the window would otherwise be drawn by the integrated GPU (on this
machine an AMD Renoir: ~29 ms per frame with mjlab's 8192 shadow map, vs ~3 ms on the
RTX 3060). Importing this module routes the viewer's OpenGL (GLX and EGL, X11 and
Wayland) to the NVIDIA GPU via PRIME render offload. Set CENTAUR_VIEWER_IGPU=1 to opt out.
"""

import os

_NV_EGL = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
if os.path.exists(_NV_EGL) and not os.environ.get("CENTAUR_VIEWER_IGPU"):
  os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
  os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
  os.environ.setdefault("__VK_LAYER_NV_optimus", "NVIDIA_only")
  os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", _NV_EGL)

import mujoco
import numpy as np
import torch

from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.base import ViewerAction

# Mouse forces: double-click a body to select it, then Ctrl + RIGHT drag pulls it
# (force, drawn as a green arrow), Ctrl + LEFT drag twists it (torque). Programmatic
# pushes on xfrc_applied (e.g. SustainedPush) get the same arrow.
_FORCE_RGBA = (0.1, 0.9, 0.2, 1.0)


class PlotlessNativeViewer(NativeMujocoViewer):
  _mouse_xfrc: tuple[int, np.ndarray] | None = None  # (body id, [6] force+torque)

  def setup(self) -> None:
    super().setup()
    assert self.viewer is not None and self.mjm is not None
    self.mjm.vis.rgba.force[:] = _FORCE_RGBA
    self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = 1

  def sync_viewer_to_env(self) -> None:
    """mjlab's mouse perturbation (Cartesian force -> qfrc_applied on the GPU), but the
    force is also remembered so the frame can draw it."""
    v, m, d = self.viewer, self.mjm, self.mjd
    if v is None or m is None or d is None:
      return
    sim_data = self.env.unwrapped.sim.data
    pert = v.perturb
    if pert.active != 0 and pert.select > 0:
      b = pert.select
      shown = d.xfrc_applied[b].copy()  # display copy: GPU pushes + last mouse force
      d.xfrc_applied[b] = 0.0
      mujoco.mjv_applyPerturbForce(m, d, pert)
      xfrc = d.xfrc_applied[b].copy()  # the mouse force alone
      d.xfrc_applied[b] = shown
      qfrc = np.zeros(m.nv)
      mujoco.mj_applyFT(m, d, xfrc[:3], xfrc[3:], d.xipos[b].copy(), b, qfrc)
      sim_data.qfrc_applied[self.env_idx] = torch.from_numpy(qfrc).to(device=sim_data.qfrc_applied.device)
      self._mouse_xfrc = (b, xfrc)
    else:
      sim_data.qfrc_applied[self.env_idx] = 0.0
      self._mouse_xfrc = None

  def _sync_env_state_to_mjdata(self, target_data, sim_data, env_idx) -> None:
    super()._sync_env_state_to_mjdata(target_data, sim_data, env_idx)
    # Display only: put the mouse force back so mjVIS_PERTFORCE draws its arrow.
    if target_data is self.mjd and self._mouse_xfrc is not None:
      if self.viewer is not None and self.viewer.perturb.active == 0:
        self._mouse_xfrc = None  # released (e.g. while paused)
      else:
        b, xfrc = self._mouse_xfrc
        target_data.xfrc_applied[b] += xfrc

  def _init_reward_plots(self, term_names) -> None:
    self._term_names = []  # nothing to plot, nothing to clear

  def _update_reward_figures(self, viewer) -> None:
    pass

  def _handle_custom_action(self, action, payload) -> bool:
    if action == ViewerAction.TOGGLE_PLOTS:
      return True  # swallow P
    return super()._handle_custom_action(action, payload)
