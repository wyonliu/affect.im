import os
import pytest
from haap import Observation, Watchman


def logged():
    # Known effect with logged actions cycling through both choices.
    return [Observation(a,.5,float(a),(0.,1.),(1.,0.),(.5,.5)) for a in [0,1]*100]


def test_separate_process_anytime_crossing_and_family_limit():
    with Watchman(horizon=2,floor=.5) as judge:
        result = judge.judge("upgrade",logged(),safety=True)
        assert result.accepted and result.threshold==40 and result.watchman_pid!=os.getpid()
        assert result.look==len(result.log_e_path)<len(logged())
        assert not judge.judge("unsafe",logged(),safety=False).accepted
        with pytest.raises(ValueError,match="exhausted"):
            judge.judge("third",logged(),safety=True)


def test_no_improvement_does_not_upgrade():
    zero = Observation(0,.5,0.,(.5,.5),(.5,.5),(.4,.6))
    with Watchman() as judge:
        out = judge.judge("flat",[zero]*100,safety=True)
        assert not out.accepted and out.estimate==0
        with pytest.raises(ValueError,match="Repeated"):
            judge.judge("flat",[zero],safety=True)


def test_propensity_floor_and_niche_margin():
    bad = Observation(0,.01,0.,(0.,1.),(1.,0.),(.2,.3))
    with Watchman(horizon=2) as judge:
        with pytest.raises(ValueError,match="logging"):
            judge.judge("bad",[bad],safety=True)
        out = judge.judge("novel",logged(),safety=True,new_niche=True)
        assert out.margin == -.08 and out.accepted


def test_adaptive_and_fixed_betting_both_run_isolated():
    with Watchman(horizon=1, floor=.5, betting="adaptive") as adaptive:
        res_a = adaptive.judge("a", logged(), safety=True)
    with Watchman(horizon=1, floor=.5, betting="fixed") as fixed:
        res_f = fixed.judge("f", logged(), safety=True)
    assert res_a.accepted and res_f.accepted
    assert res_a.watchman_pid != os.getpid() and res_f.watchman_pid != os.getpid()

