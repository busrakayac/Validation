"""Extract the first (main FSI) Newton solve per timestep from Nutils HTML logs."""
import argparse
import csv
import re
from pathlib import Path

STEP = re.compile(r'<div class="title">timestep (\d+)/\d+</div>')
ITER = re.compile(r'<div class="title">iter (\d+)</div>')
RES = re.compile(r'>residual norm: ([\deE+.-]+)')
RELAX = re.compile(r'>update accepted at relaxation ([\deE+.-]+)')
DT = re.compile(r'dynamic=timestep=([\deE+.-]+)(ms|s),')
FIELDS = ['step','time_s','initial_residual','last_residual','iterations_attempted','iterations_with_residual','min_relaxation','status']


def extract(path, output):
    step = dt = None
    mode = 'idle'
    row = None
    depth = 0
    with open(path, encoding='utf-8', errors='replace') as source, open(output, 'w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for line in source:
            if dt is None:
                m = DT.search(line)
                if m: dt = float(m[1]) * (1e-3 if m[2] == 'ms' else 1.)
            if 'timestep ' in line and (m := STEP.search(line)):
                if row is not None: writer.writerow(row)
                step = int(m[1]); mode = 'waiting'
                row = dict(step=step, time_s=step*dt if dt is not None else '', status='incomplete')
            elif mode == 'waiting' and '<div class="title">solve</div>' in line:
                mode = 'solve'; depth = 1; iteration = None
            elif mode == 'solve':
                if '<div class="context">' in line:
                    depth += 1
                    if (m := ITER.search(line)):
                        iteration = int(m[1]); row['iterations_attempted'] = iteration
                if iteration is not None and (m := RES.search(line)):
                    v = float(m[1]); row['last_residual'] = v; row['iterations_with_residual'] = iteration
                    if iteration == 0: row['initial_residual'] = v
                if (m := RELAX.search(line)):
                    v = float(m[1]); row['min_relaxation'] = min(v, row.get('min_relaxation', v))
                if '</div><div class="end"></div></div>' in line:
                    depth -= 1
                    if depth == 0:
                        mode = 'done'; row['status'] = 'solve_returned' if row.get('last_residual', float('inf')) <= 1e-9 else 'not_converged_or_incomplete'
            elif mode == 'done' and 'Newton failed.' in line:
                row['status'] = 'failed'
        if row is not None: writer.writerow(row)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('-o', '--output', type=Path, default=Path('newton_history.csv'))
    a = p.parse_args(); extract(a.log, a.output)
