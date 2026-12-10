"""Read-only per-step FSI diagnostics for the Gao adaptive solver (Nutils 9.1)."""
import csv
import os
from pathlib import Path
import numpy as np
from nutils import function
import treelog as log

ACC_NAMES = ('solid', 'mesh', 'relative', 'ale', 'fluid')
BLOCK_NAMES = ('u', 'p', 'solid', 'mesh', 'ps', 'cm', 'lam', 'lamf')


def _metrics(a, previous):
    mag = np.linalg.norm(a, axis=-1)
    cosine = ratio = np.nan
    if previous is not None and previous.shape == a.shape:
        na, nb = np.linalg.norm(a), np.linalg.norm(previous)
        if np.isfinite(na) and np.isfinite(nb) and nb > 0:
            ratio = na / nb
            if na > 0:
                cosine = np.clip(np.vdot(a, previous).real / (na * nb), -1., 1.)
    return [float(mag.max()), float(np.sqrt(np.mean(mag**2))), float(cosine), float(ratio)]


class FSIDiagnostics:
    def __init__(self):
        self.res_stride = int(os.environ.get('DIAG_RES_EVERY', '100'))
        self.acc_path = Path('acceleration_history.csv')
        self.res_path = Path('predictor_residuals.csv')
        self.acc_fields = ['step', 'time_s', 'remesh_count', 'stage', 'Jf_min', 'Jf_max', 'Js_min', 'Js_max'] + [f'{n}_{s}' for n in ACC_NAMES for s in ('max_m_s2', 'rms_m_s2', 'cos_prev', 'norm_ratio_prev')]
        self.res_fields = ['step', 'time_s', 'remesh_count'] + [f'R_{n}' for n in BLOCK_NAMES] + ['R_total']
        for path, fields in ((self.acc_path, self.acc_fields), (self.res_path, self.res_fields)):
            with path.open('w', newline='') as f:
                csv.writer(f).writerow(fields)
        self.acc_epoch = self.res_epoch = None
        self.previous = {}
        self.acc_disabled = self.res_disabled = False

    @staticmethod
    def _append(path, row):
        with path.open('a', newline='') as f:
            csv.writer(f).writerow(row)

    def accelerations(self, step, t_s, epoch, stage, args, solid_bezier, fluid_bezier, ns, state, Jf, Js):
        if self.acc_disabled:
            return
        try:
            if self.acc_epoch != epoch:
                self.acc_expr = [solid_bezier.bind(ns.a), fluid_bezier.bind(state['a_field']), fluid_bezier.bind(state['arel_field']), fluid_bezier.bind(state['material_acc_field'])]
                # Never compare fluid arrays across different meshes.
                self.previous = {k: v for k, v in self.previous.items() if k == 'solid'}
                self.acc_epoch = epoch
            a_s, a_m, a_r, a_f = [np.asarray(v / 'm/s2', dtype=float) for v in function.eval(self.acc_expr, arguments=args)]
            arrays = dict(zip(ACC_NAMES, (a_s, a_m, a_r, a_m + a_r, a_f)))
            row = [step, t_s, epoch, stage, float(Jf.min()), float(Jf.max()), float(Js.min()), float(Js.max())]
            for name, a in arrays.items():
                row.extend(_metrics(a, self.previous.get(name) if stage == 'converged' else None))
                if stage == 'converged' or name != 'solid':
                    self.previous[name] = a.copy()
            self._append(self.acc_path, row)
        except Exception as exc:
            self.acc_disabled = True
            log.info(f'[FSI DIAGNOSTICS WARNING] Acceleration diagnostics disabled: {exc!r}')

    def before_solve(self, step, t_s, epoch, args, cons, res, dfluid_mask, force=False):
        """Optional extra assembly of free residual blocks at the constrained predictor."""
        if self.res_disabled or self.res_stride <= 0 or not (force or step <= 10 or step % self.res_stride == 0):
            return
        try:
            if self.res_epoch != epoch:
                available = function.arguments_for(res)
                self.res_names = [name for name in ('u','p','d','dm','ps','cm','lam','lamf') if name+'test' in available]
                self.res_expr = [res.derivative(name+'test') for name in self.res_names]
                self.res_epoch = epoch
            # Apply prescribed values to a separate dictionary, never modify solver arguments.
            pred = dict(args)
            masks = {}
            for name in self.res_names:
                if name not in pred:
                    pred[name] = np.zeros(function.arguments_for(res)[name].shape)
                if name in cons:
                    c = np.asarray(cons[name])
                    masks[name] = ~np.isfinite(c)
                    pred[name] = np.where(masks[name], pred[name], c)
                else:
                    masks[name] = np.ones_like(pred[name], dtype=bool)
            norms = {}
            for name, value in zip(self.res_names, function.eval(self.res_expr, arguments=pred)):
                v = np.asarray(value, dtype=float)
                free = masks[name].reshape(-1)
                v = v.reshape(-1)
                if name == 'd' and epoch == 0:
                    mesh = np.asarray(dfluid_mask, dtype=bool).reshape(-1)
                    norms['solid'] = np.linalg.norm(v[free & ~mesh])
                    norms['mesh'] = np.linalg.norm(v[free & mesh])
                else:
                    norms[{'d':'solid','dm':'mesh'}.get(name,name)] = np.linalg.norm(v[free])
            total = np.linalg.norm(list(norms.values()))
            self._append(self.res_path, [step, t_s, epoch] + [norms.get(n, np.nan) for n in BLOCK_NAMES] + [total])
        except Exception as exc:
            self.res_disabled = True
            log.info(f'[FSI DIAGNOSTICS WARNING] Predictor residual diagnostics disabled: {exc!r}')
