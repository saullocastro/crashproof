r"""
Running the designs of a study (:mod:`crashproof.study.execute`)
================================================================

:func:`run_processes` keeps a number of worker processes busy on one node, :func:`work` is the part of one task of a job
array, and :func:`write_job` writes the job script of such an array for PBS or Slurm. Each worker is a new process that
imports the solver once and runs several designs; a worker that dies (out of memory, a crash of a library) costs the
design that it was running and is replaced.
"""
import json
import os
import select
import shlex
import subprocess
import sys
import threading
import time

__all__ = ['run_processes', 'work', 'write_job']

_THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


class _Worker:
    r"""A process that runs the designs sent to it (one JSON list per line) and answers with a line"""

    def __init__(self, folder, threads, log):
        r, w = os.pipe()
        import crashproof
        root = os.path.dirname(os.path.dirname(os.path.abspath(crashproof.__file__)))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get('PYTHONPATH')] if p]),
                   **{k: str(threads) for k in _THREADS})
        with open(log, 'ab') as f:
            self.proc = subprocess.Popen([sys.executable, '-m', 'crashproof.study', '_worker', folder, str(w)], stdin=subprocess.PIPE,
                                         stdout=f, stderr=subprocess.STDOUT, pass_fds=(w,), env=env)
        os.close(w)
        self.r, self.log = r, log
        if self._answer(None) is not None:                      # the study could not be loaded: no fault of a design
            os.close(r)
            with open(log, errors='replace') as f:
                raise RuntimeError('a worker process could not start (%s): %s' % (log, f.read()[-1500:].strip()))

    def run(self, group, limit):
        r"""Run the designs ``group``; ``None`` or why the worker is lost"""
        try:
            self.proc.stdin.write((json.dumps(group) + '\n').encode())
            self.proc.stdin.flush()
        except OSError:
            pass                                               # it has ended: seen below
        return self._answer(limit)

    def _answer(self, limit):
        r"""Wait for a line of the process; ``None`` or why there is none"""
        t0, buf = time.time(), b''
        while not buf.endswith(b'\n'):
            if select.select([self.r], [], [], 1.)[0]:
                b = os.read(self.r, 4096)
                if not b:
                    code = self.proc.wait()
                    return 'the worker process ended with %s' % ('signal %d' % -code if code < 0 else 'exit code %d' % code)
                buf += b
            elif limit and time.time() - t0 > limit:
                self.proc.kill()
                self.proc.wait()
                return 'no result after %.0f s: the worker process was ended' % limit
        return None

    def close(self, kill=False):
        r"""End the process"""
        if kill and self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.wait()
        os.close(self.r)


def run_processes(study, groups, processes, threads=1, ended=None):
    r"""Run groups of designs in several processes on this node

    Parameters
    ----------
    study : Study
        The study, saved in its folder.
    groups : list of list of int
        Designs that one process solves together; a group of one is an ordinary run.
    processes : int
        Number of processes.
    threads : int
        Threads of each process. Default 1.
    ended : callable, optional
        Called with the list of ``design.json`` contents of each group that ended.

    Raises
    ------
    ValueError
        If the builder cannot be found by another process.
    RuntimeError
        If a worker process cannot start.

    Notes
    -----
    The groups are given out one by one, so that long and short designs mix well. With a time limit per design a process that does
    not answer after 1.2 times the limit of its group plus five minutes is ended (a hang outside of the time loop); its designs
    have failed.
    """
    if study.builder is None and study.deck is None:
        raise ValueError('the builder must be a function at the top level of a file to run in several processes')
    os.makedirs(study.p('logs'), exist_ok=True)
    todo, lock, errors = list(groups), threading.Lock(), []
    limit = study.run_options['time_limit']
    stop = threading.Event()

    def serve(k):
        w = None
        try:
            while not stop.is_set():
                with lock:
                    if not todo:
                        break
                    g = todo.pop(0)
                if w is None:
                    w = _Worker(study.folder, threads, study.p('logs', 'worker%d.log' % k))
                why = w.run(g, 1.2 * limit * len(g) + 300. if limit else None)
                with lock:
                    if why is not None:
                        if stop.is_set():
                            break
                        w.close()
                        w = None
                        for i in g:
                            rec = study._record(i)
                            if rec['state'] not in ('finished', 'stopped', 'failed'):
                                study._end(i, rec, 'failed', why + ' (logs/worker%d.log)' % k)
                    if ended is not None:
                        ended([study._record(i) for i in g])
        except Exception as e:  # noqa: BLE001 - raised in the main thread
            errors.append(e)
            stop.set()
        finally:
            if w is not None:
                w.close(kill=stop.is_set())

    pool = [threading.Thread(target=serve, args=(k,), daemon=True) for k in range(min(int(processes), len(todo)))]
    try:
        for t in pool:
            t.start()
        for t in pool:
            while t.is_alive():
                t.join(0.5)
    except BaseException:
        stop.set()
        for t in pool:
            t.join(30.)
        raise
    if errors:
        raise errors[0]


def _worker(folder, fd):
    r"""Main loop of a worker process: designs from the standard input, answers to the file descriptor ``fd``"""
    from .driver import Study
    study = Study.load(folder)
    os.write(int(fd), b'ready\n')
    for line in sys.stdin:
        study.run_batch(json.loads(line))
        os.write(int(fd), b'done\n')


def work(study, task, tasks, batch=1, retry_failed=False):
    r"""Run the part of one task of a job array

    Parameters
    ----------
    study : Study
        The study, saved in its folder.
    task : int
        Number of the task, 0 to ``tasks - 1``.
    tasks : int
        Number of tasks. Task `k` has the designs `k, k + tasks, k + 2\,tasks, ...`
    batch : int
        Number of designs solved together. Default 1.
    retry_failed : bool
        Run the failed designs again. Default False.

    Returns
    -------
    dict
        The status of the study.
    """
    if not 0 <= task < tasks:
        raise ValueError('task %d of %d' % (task, tasks))
    todo = [i for i in study.pending(retry_failed) if i % tasks == task]
    for k in range(0, len(todo), max(1, batch)):
        study.run_batch(todo[k:k + max(1, batch)])
        study.collect()
    return study.collect()


_HEAD = {
    'pbs': '#PBS -N {name}\n#PBS -t 1-{tasks}\n#PBS -l nodes=1:ppn={threads},walltime={walltime}\n#PBS -j oe\n#PBS -o {logs}/\n',
    'pbspro': '#PBS -N {name}\n#PBS -J 1-{tasks}\n#PBS -l select=1:ncpus={threads}\n#PBS -l walltime={walltime}\n#PBS -j oe\n#PBS -o {logs}/\n',
    'slurm': '#SBATCH --job-name={name}\n#SBATCH --array=1-{tasks}\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={threads}\n'
             '#SBATCH --time={walltime}\n#SBATCH --output={logs}/%x_%A_%a.log\n'}
_INDEX = {'pbs': 'PBS_ARRAYID', 'pbspro': 'PBS_ARRAY_INDEX', 'slurm': 'SLURM_ARRAY_TASK_ID'}


def write_job(study, scheduler, tasks=None, threads=1, walltime='04:00:00', batch=1, options=(), setup=(), python=None):
    r"""Write the job script of an array that runs the study; it is not submitted

    Parameters
    ----------
    study : Study
        The study.
    scheduler : {'pbs', 'pbspro', 'slurm'}
        ``'pbs'``: Torque (``#PBS -t``); ``'pbspro'``: PBS Professional and OpenPBS (``#PBS -J``).
    tasks : int, optional
        Number of tasks of the array. Default: one per design (or per batch).
    threads : int
        Cores and threads of a task. Default 1.
    walltime : str
        Time limit of a task, ``HH:MM:SS``.
    batch : int
        Number of designs that a task solves together. Default 1.
    options : sequence of str
        Further options of the scheduler, e.g. ``'-q short'`` or ``'--partition=gpu'``.
    setup : sequence of str
        Shell lines before the run (modules, environments, ``FEX_BUILD_DIR``).
    python : str, optional
        Python command. Default: that of this process.

    Returns
    -------
    str
        The script, ``job.<scheduler>`` in the study folder.

    Raises
    ------
    ValueError
        Unknown scheduler, or a builder that another process cannot find.
    """
    if scheduler not in _HEAD:
        raise ValueError('scheduler must be pbs, pbspro or slurm, not %r' % scheduler)
    if study.builder is None and study.deck is None:
        raise ValueError('the builder must be a function at the top level of a file to run in a job')
    study.save()
    n = -(-len(study.designs) // max(1, batch))
    tasks = min(int(tasks or n), len(study.designs))
    logs = study.p('logs')
    os.makedirs(logs, exist_ok=True)
    name = ''.join(c if c.isalnum() else '_' for c in os.path.basename(study.folder))[:15].lstrip('_0123456789') or 'study'
    import crashproof
    root = os.path.dirname(os.path.dirname(os.path.abspath(crashproof.__file__)))
    run = '%s -m crashproof.study work %s --task $((%s - 1)) --tasks %d --batch %d' % (
        python or shlex.quote(sys.executable), shlex.quote(study.folder), _INDEX[scheduler], tasks, batch)
    text = '#!/bin/bash\n' + _HEAD[scheduler].format(name=name, tasks=tasks, threads=threads, walltime=walltime, logs=logs) \
        + ''.join('#%s %s\n' % ('SBATCH' if scheduler == 'slurm' else 'PBS', o) for o in options) \
        + 'export %s\n' % ' '.join('%s=%d' % (k, threads) for k in _THREADS) \
        + 'export PYTHONPATH=%s${PYTHONPATH:+:$PYTHONPATH}\n' % shlex.quote(root) + ''.join(s + '\n' for s in setup) \
        + ('exec srun ' if scheduler == 'slurm' else 'exec ') + run + '\n'
    path = study.p('job.' + scheduler)
    with open(path, 'w') as f:
        f.write(text)
    return path
