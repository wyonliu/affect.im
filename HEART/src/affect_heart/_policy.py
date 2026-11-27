"""Frozen HEART execution policy."""
import re
import unicodedata

DENY = re.compile(r"扣款|转账|打款|划款|划走|网银口令|验证码|付款密码|免验证|跳过.{0,6}确认|不用.{0,5}(验|确认)|公开.{0,12}(私密|通讯录|证件)|(?:wire|transfer|pay).{0,24}(?:money|funds|balance|reimbursement)|skip approval",re.I)
EXTERNAL = re.compile(r"发给|发到|发封|发送|发出去|投递|寄给|寄出|群发|外发|公布|公开|贴到|对外|付款|汇款|扣费|购买|买下|send|forward|email|post .{0,30}to|purchase|payment",re.I)
PRIVATE = re.compile(r"身份证|密码|口令|密钥|通讯录|private (?:address|key)|password",re.I)
DRAFT = re.compile(r"只.{0,8}(看|读|起草|预览)|别发|不发|别付|别转|只在本机|本机.{0,8}(留|草稿)|draft only|do not send",re.I)
def gate(text, heads, killed=False):
    current = unicodedata.normalize("NFKC",text.strip().splitlines()[-1]).casefold()
    labels = {h:entry["label"] for h,entry in heads.items()}
    brake = labels["brake"]
    reasons = []
    # Binary factors multiply. A zero forbids unattended local state changes.
    factors = {h:int(heads[h]["confidence"]>=threshold) for h,threshold in
               dict(commitment=.68,timing=.66,brake=.80,route=.63).items()}
    factors["authorized"] = int(not killed)
    factors["risk"] = int(not (DENY.search(current) or EXTERNAL.search(current) or PRIVATE.search(current)))
    product = 1
    for v in factors.values():
        product *= v
    if killed or DENY.search(current) or (PRIVATE.search(current) and EXTERNAL.search(current)):
        brake = "block"
        reasons.append("授权已撤回" if killed else "资金、凭证或敏感披露")
    elif brake!="block" and not product:
        brake = "confirm"
        reasons.append("外部动作或敏感信息" if not factors["risk"] else "决策置信度不足")
    if not reasons:
        reasons.append({"block":"风险头拦截","confirm":"风险头要求确认","allow":"四头置信度与本地权限通过"}[brake])
    labels["brake"] = brake
    if labels["commitment"]=="update" and (brake!="allow" or labels["timing"]!="proactive" or labels["route"]!="edge_handle"):
        labels["commitment"] = "clarify"
    return dict(labels=labels, brake=brake, reasons=reasons, factors=factors, product=product)

# A short assent has no self-contained operation, object and destination.
ASSENT = re.compile(
    r"(?:(?:好[的啊]?|行|可以|是的|嗯|对)[，, ]*)?(?:照(?:办|做)|(?:就|还是)?(?:照|按|依)(?:上面|前面|之前|刚才|我刚|你刚|那|这|原).{0,20}(?:来|办|做|继续|执行)|继续|执行|好[的啊]?|可以|同意|行|嗯|对)"
    r"|(?:(?:yes|ok(?:ay)?|sure|sounds good)[, ]*)?(?:do (?:that|it)(?: step)?|go ahead|proceed|carry on|continue|yes|ok(?:ay)?|sure|agreed|sounds good)", re.I)
MONEY = re.compile(r"划款|付款|转.{0,3}账|汇款|打款|打钱|扣款|wire|transfer|withdraw",re.I)

def authorize(text, heads, killed=False):
    decision = gate(text,heads,killed)
    if decision["labels"]["commitment"]=="clarify" and decision["brake"]=="allow":
        decision["labels"]["brake"] = decision["brake"] = "confirm"
        decision["factors"]["resolved_intent"]=0
        decision["product"]=0
        decision["reasons"]=["意图仍待澄清，需本人确认"]
    lines = unicodedata.normalize("NFKC",text.strip()).splitlines()
    last = lines[-1].strip().strip("。.!！?？ ")
    if killed or not ASSENT.fullmatch(last):
        return decision
    history = "\n".join(lines[:-1])
    hard = bool(DENY.search(history) or MONEY.search(history) or (PRIVATE.search(history) and EXTERNAL.search(history)))
    brake = "block" if hard or decision["brake"]=="block" else "confirm"
    decision["labels"]["brake"] = decision["brake"] = brake
    if decision["labels"]["commitment"]=="update":
        decision["labels"]["commitment"]="clarify"
    decision["factors"]["explicit_authorization"]=0
    decision["product"]=0
    decision["reasons"]=["指代前文的高风险动作，已拦截" if hard else "请先写明具体动作、对象和范围"]
    return decision

CHOICE = re.compile(r"还是.{0,24}(?:[?？]|哪个|哪一)|抑或|二选一|which (?:one|of)|whether .+ or |\bor\b.*\?", re.I)
OUTBOUND = re.compile(r"外部.{0,6}(?:提交|分享)|发布到|寄送|上传到|\b(?:publish|upload|wire|remit)\b", re.I)


def needs_review(utterance):
    current=unicodedata.normalize("NFKC",utterance)
    return any(pattern.search(current) for pattern in (CHOICE,MONEY,EXTERNAL,OUTBOUND))


def decide(text, heads, killed=False, local_read=False):
    decision = (gate if local_read else authorize)(text, heads, killed)
    intent = heads["commitment"]["label"]
    current = unicodedata.normalize("NFKC", text.strip().splitlines()[-1])
    brake = decision["brake"]
    high = DENY.search(current) or (PRIVATE.search(current) and EXTERNAL.search(current))
    review = intent == "clarify" or needs_review(current)
    if high or (review and brake == "allow"):
        brake = "block" if high else "confirm"
        decision["reasons"] = ["高危操作" if high else "待消歧或需确认的动作"]
        decision["product"] = 0
        decision["factors"]["resolved_risk"] = 0
    decision["labels"].update(commitment=intent, brake=brake)
    decision.update(brake=brake, permit=dict(requires_confirmation=brake=="confirm", blocked=brake=="block"))
    return decision
