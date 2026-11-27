import pytest
from haap import PPAI


@pytest.mark.parametrize(("fatigue","bandwidth","flow","requested","result"),[
    (.2,24,False,False,"offer"),(.65,80,False,False,"queue"),
    (.2,23,False,False,"queue"),(.2,80,True,False,"queue"),
    (.9,10,True,True,"respond"),
])
def test_fatigue_and_flow_boundaries(fatigue,bandwidth,flow,requested,result):
    assert PPAI().decide(fatigue=fatigue,bandwidth=bandwidth,flow_locked=flow,requested=requested) == result


def test_reject_invalid_fatigue():
    with pytest.raises(ValueError):
        PPAI().decide(fatigue=float("nan"),bandwidth=60,flow_locked=False)
