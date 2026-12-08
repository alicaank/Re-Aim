"""Motion gain compensation (Sec. 3 of the paper).

Standalone module (NumPy/SciPy only): `camera-loop prepare` and `reaim` copy it into the workspace as
analysis/reaim/models/gain.py, where the model runners import it."""
import numpy as np


class ProjectedGainFloor:
 """Rectified projected motion gain, the same code for every model.

 Each feedback interval contributes only the part of the measured motion that goes along the commanded motion, so
 zero-mean measurement wobble cancels instead of adding up:
   translation: dc = R(C_prev)^T (c - c_prev), dm = R(M_prev)^T (m - m_prev)   (each in the camera's own frame at the
                interval start);  along = dm . dc/|dc|
   rotation:    wc = rotvec(R(C_prev)^T R(C)), wm = rotvec(R(M_prev)^T R(M))    (camera-frame turn, axis * angle);
                along = wm . wc/|wc|
   g_t = max(1, sum(along_t) / sum(|dc|)),  g_r = max(1, sum(along_r) / sum(|wc|))   (running totals since the start)
 A ratio keeps its previous value (start 1) when it is undefined: nothing commanded yet, a non-finite measurement, or a
 total along the command <= 0. The floor at 1 means the rule only shrinks the next commands (the model moves or turns
 more than told) and never enlarges them; g_t = g_r = 1 is Re-Aim without gain compensation. The raw ratios are logged
 as g_raw / g_rot_raw. apply() divides the next chunk's offsets from the current command pose: translation by g_t,
 rotation (axis-angle, world frame) by g_r. Poses are 4x4 camera-to-world."""
 def __init__(self,start_command,start_measured):
  self.cmd=np.asarray(start_command,np.float64).copy();self.meas=np.asarray(start_measured,np.float64).copy()
  self.CD=self.RD=self.CA=self.RA=0.0;self.g_t=1.0;self.g_r=1.0
 def update(self,command,measured):
  from scipy.spatial.transform import Rotation
  C=np.asarray(command,np.float64);M=np.asarray(measured,np.float64);Cp=self.cmd;Mp=self.meas
  dc=Cp[:3,:3].T@(C[:3,3]-Cp[:3,3]);dm=Mp[:3,:3].T@(M[:3,3]-Mp[:3,3])
  wc=Rotation.from_matrix(Cp[:3,:3].T@C[:3,:3]).as_rotvec();wm=Rotation.from_matrix(Mp[:3,:3].T@M[:3,:3]).as_rotvec()
  nc=float(np.linalg.norm(dc));nw=float(np.linalg.norm(wc))
  at=float(dm@dc/nc) if nc>0 else 0.0;ar=float(wm@wc/nw) if nw>0 else 0.0
  if np.isfinite(at) and np.isfinite(nc):
   self.CD+=nc;self.RD+=at
   if self.CD>0 and self.RD>0:self.g_t=self.RD/self.CD
  if np.isfinite(ar) and np.isfinite(nw):
   self.CA+=nw;self.RA+=ar
   if self.CA>0 and self.RA>0:self.g_r=self.RA/self.CA
  self.cmd=C.copy();self.meas=M.copy()
  out=dict(g=self.g_t,g_rot=self.g_r,commanded_disp=nc,realized_disp=float(np.linalg.norm(dm)),realized_along=at,
           commanded_angle_deg=float(np.degrees(nw)),realized_angle_deg=float(np.degrees(np.linalg.norm(wm))),
           realized_along_angle_deg=float(np.degrees(ar)),total_commanded=self.CD,total_realized_along=self.RD,
           total_commanded_angle_deg=float(np.degrees(self.CA)),total_realized_along_angle_deg=float(np.degrees(self.RA)))
  raw_t=self.RD/self.CD if self.CD>0 else 1.0;raw_r=self.RA/self.CA if self.CA>0 else 1.0
  self.g_t=max(1.0,self.g_t);self.g_r=max(1.0,self.g_r)
  out.update(g=self.g_t,g_rot=self.g_r,g_raw=raw_t,g_rot_raw=raw_r)
  return out
 def apply(self,commands,ref):
  from scipy.spatial.transform import Rotation
  out=np.asarray(commands,np.float64).copy();ref=np.asarray(ref,np.float64)
  out[:,:3,3]=ref[:3,3]+(out[:,:3,3]-ref[:3,3])/self.g_t
  rel=Rotation.from_matrix(out[:,:3,:3]@ref[:3,:3].T)
  out[:,:3,:3]=Rotation.from_rotvec(rel.as_rotvec()/self.g_r).as_matrix()@ref[:3,:3]
  return out

