import pytest
from haap import Evidence, HAMA, KillToken, Uplink
from haap.core.hama import BudgetExceeded


def token(mode="exec", grants=("read","dispatch"), budget=64, unit="characters"):
    return Uplink("Keep the original premise.","project",grants,mode,.3,budget,unit)


def test_latest_authorized_slot_survives_distractors():
    a = Evidence("old","project","place","old",1,"owner")
    b = Evidence("new","project","place","current",2,"owner")
    c = Evidence("receipt","project","place","conflicting",99,"receipt",True)
    d = Evidence("peer","other-project","place","wrong project",999,"owner")
    frame = HAMA().compile(token(),[d,b,c,a])
    assert frame.slots["ActivePolicy"] == {"place":"current"}
    assert frame.provenance == {"place":"new"}
    assert frame.slots["SupersededBan"] == ["old","receipt"]
    assert frame.dispatch(lambda f:f.text) == "place：current"


def test_conflicting_owner_tie_requires_clarification():
    rows = [Evidence(k,"project","place",k,2,"owner") for k in ("a","b")]
    with pytest.raises(ValueError,match="Conflicting authoritative"):
        HAMA().compile(token(),rows)


@pytest.mark.parametrize("grants", [[],["dispatch"]])
def test_read_grant_required(grants):
    with pytest.raises(PermissionError):
        HAMA().compile(token(grants=grants))


def test_optional_model_cannot_set_locked_slots_or_dispatch():
    e = Evidence("auth","project","place","east",1,"owner")
    frame = HAMA().compile(token("amplify"),[e],generate=lambda system,idea:"How about west?")
    assert frame.slots["ActivePolicy"]["place"] == "east"
    assert frame.belief == "Keep the original premise."
    with pytest.raises(PermissionError):
        frame.dispatch(lambda f:None)


def test_exec_does_not_overwrite_authority_with_model_text():
    frame = HAMA().compile(token(),generate=lambda *_:pytest.fail("exec may not call the model"))
    assert not frame.provenance
    with pytest.raises(PermissionError,match="slot"):
        frame.dispatch(lambda f:pytest.fail("no unauthorized dispatch"))


def test_budget_does_not_silently_truncate():
    with pytest.raises(BudgetExceeded):
        HAMA().compile(token("amplify",budget=12))
    with pytest.raises(ValueError,match="tokenizer"):
        HAMA().compile(token(unit="tokens"))
    assert HAMA().compile(token(unit="tokens"),count=lambda s:1).text


def test_kill_token_expiry_and_revocation():
    now = [10.]
    lease = KillToken(clock=lambda:now[0])
    now[0] = 10.999
    lease.require_live()
    now[0] = 11.
    with pytest.raises(PermissionError):
        lease.require_live()
    lease = KillToken()
    lease.revoke()
    with pytest.raises(PermissionError):
        lease.require_live()


def test_unverified_receipt_rejected():
    with pytest.raises(ValueError,match="verify"):
        Evidence("a","project","slot","assertion",1,"receipt")
