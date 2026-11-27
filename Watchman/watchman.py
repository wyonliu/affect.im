"""Process-isolated E-value tests on bounded paired doubly robust contrasts."""
from dataclasses import dataclass
from math import exp, isfinite, log, log1p
from multiprocessing import get_context
from threading import Lock


@dataclass(frozen=True)
class Observation:
    """One ordered logged outcome and forecasts fixed before observing its reward."""
    action: int
    propensity: float
    reward: float
    candidate: tuple[float, ...]
    incumbent: tuple[float, ...]
    forecast: tuple[float, ...]

    def contrast(self, floor):
        if (not 0 <= self.action < len(self.forecast) or not floor <= self.propensity <= 1
                or not 0 <= self.reward <= 1 or not all(0 <= q <= 1 for q in self.forecast)):
            raise ValueError("Invalid bounded observation or inadequate logging support")
        for policy in (self.candidate, self.incumbent):
            if (len(policy) != len(self.forecast) or any(not 0 <= p <= 1 for p in policy)
                    or abs(sum(policy)-1) > 1e-9):
                raise ValueError("Candidate and incumbent must be action distributions")
        diff = tuple(a-b for a,b in zip(self.candidate, self.incumbent))
        dm = sum(d*q for d,q in zip(diff, self.forecast))
        return dm + diff[self.action]*(self.reward-self.forecast[self.action])/self.propensity


@dataclass(frozen=True)
class Verdict:
    candidate_id: str
    accepted: bool
    estimate: float
    log_e_value: float
    log_e_path: tuple[float, ...]
    threshold: float
    margin: float
    look: int
    watchman_pid: int


def _calculate(candidate_id, observations, floor, alpha, margin, safety, betting="adaptive"):
    from os import getpid
    if not observations:
        raise ValueError("Watchman requires fresh logged observations")
    # Each paired DR increment is bounded below by -1-1/floor.
    # Both betting modes keep factors >= 0.1 > 0 under the declared null.
    scale = 1+1/floor+max(margin,0)
    threshold = 1/alpha
    log_thresh = log(threshold)
    path = []
    total = 0.
    if betting == "fixed":
        bets = [.05/scale,.15/scale,.35/scale,.65/scale,.9/scale]
        logs = [0.]*len(bets)
        for look, observation in enumerate(observations, 1):
            value = observation.contrast(floor)
            total += value
            logs = [past+log1p(bet*(value-margin)) for past,bet in zip(logs,bets)]
            largest = max(logs)
            path.append(largest+log(sum(exp(v-largest) for v in logs)/len(logs)))
            if path[-1] >= log_thresh:
                break
    elif betting == "adaptive":
        # Strictly F_{t-1}-predictable Empirical-Bernstein Kelly betting
        # (Waudby-Smith & Ramdas, JRSS-B 2024): lambda_t uses only psi_1..psi_{t-1}
        # and is capped at 0.9/scale so 1 + lambda_t * psi_t >= 0.1 > 0 a.s.
        cap = .9/scale
        log_e = 0.
        s1 = 0.
        s2 = 0.
        for look, observation in enumerate(observations, 1):
            value = observation.contrast(floor)
            total += value
            psi = value-margin
            if look == 1:
                lam = 0.
            else:
                mu = s1/(look-1)
                v_hat = (s2+1.)/look
                lam = max(0., min(cap, mu/v_hat))
            log_e += log1p(lam*psi)
            path.append(log_e)
            if log_e >= log_thresh:
                break
            s1 += psi
            s2 += psi*psi
    else:
        raise ValueError("Unsupported Watchman betting strategy")
    return Verdict(candidate_id, bool(safety and path[-1] >= log_thresh), total/look,
                   path[-1], tuple(path), threshold, margin, look, getpid())


def _serve(conn):
    with conn:
        while True:
            try:
                job = conn.recv()
            except EOFError:
                return
            if job is None:
                return
            try:
                conn.send((True, _calculate(*job)))
            except (TypeError, ValueError, ArithmeticError) as error:
                conn.send((False, str(error)))


class Watchman:
    """One candidate per generation, with explicit family-wise alpha spending.

    Caller supplies validated provenance, positive logging support and fresh
    ordered observations. Process isolation does not establish these assumptions.
    """
    def __init__(self, *, alpha=.05, horizon=None, floor=.05, timeout=15, betting="adaptive"):
        if (not 0 < alpha < 1 or not 0 < floor <= 1 or not isfinite(timeout)
                or timeout <= 0 or horizon is not None and (type(horizon) is not int or horizon < 1)
                or betting not in ("adaptive", "fixed")):
            raise ValueError("Invalid Watchman configuration")
        self.alpha, self.horizon, self.floor, self.timeout = alpha, horizon, floor, timeout
        self.betting = betting
        self._seen = set()
        self._lock = Lock()
        self._proc = None

    def __enter__(self):
        with self._lock:
            if self._proc is not None:
                raise RuntimeError("Watchman already running")
            ctx = get_context("spawn")
            self._conn, other = ctx.Pipe()
            self._proc = ctx.Process(target=_serve, args=(other,))
            self._proc.start()
            other.close()
        return self

    def judge(self, candidate_id, observations, *, safety, new_niche=False,
              improvement=.008, noninferiority=.08):
        if (not isinstance(candidate_id,str) or not candidate_id or type(safety) is not bool
                or not 0 <= improvement < 1 or not 0 <= noninferiority < 1):
            raise ValueError("Invalid Watchman candidate or gate margins")
        with self._lock:
            if self._proc is None or not self._proc.is_alive():
                raise RuntimeError("Start Watchman with a context manager")
            if candidate_id in self._seen:
                raise ValueError("Repeated candidate would spend alpha twice")
            generation = len(self._seen)+1
            if self.horizon is not None and generation > self.horizon:
                raise ValueError("Watchman testing horizon exhausted")
            alpha = self.alpha/self.horizon if self.horizon else self.alpha/(generation*(generation+1))
            margin = -noninferiority if new_niche else improvement
            self._conn.send((candidate_id,tuple(observations),self.floor,alpha,margin,safety,self.betting))
            self._seen.add(candidate_id)
            if not self._conn.poll(self.timeout):
                self._proc.terminate()
                raise TimeoutError("Watchman timed out")
            ok, result = self._conn.recv()
            if not ok:
                raise ValueError(result)
            return result

    def __exit__(self, *_):
        with self._lock:
            if self._proc is None:
                return
            if self._proc.is_alive():
                try:
                    self._conn.send(None)
                except (BrokenPipeError, EOFError):
                    pass
            self._conn.close()
            self._proc.join(2)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(2)
            self._proc = None
