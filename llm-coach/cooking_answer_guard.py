"""Validate before display; preserve valid alternatives and request one bounded repair."""
import copy,re
from app.services import allergy
from app.services.cooking_question_intent import scoped_context,alt_match,is_alternative_request,is_other_eater
from app.services.cooking_source_answer import reported_allergens,CARD_REF
NEGATIVE_UNCERTAINTY=re.compile(r'(?:확신|확정|단정|보장).{0,14}(?:없|못|않|어렵)|안전하지\s*않|적합하지\s*않|안심.{0,12}(?:없|못|않)|(?:안전|적합|적절).{0,20}(?:뜻은?\s*아니|의미하지\s*않)|확인.{0,8}전에는.{0,12}(?:없|못)')
def guarded_terms(label,text):
    found=allergy._word_hits(label,text)
    # An existing dictionary row with an empty allergen list is unknown, not
    # proof of absence. Recover explicit question terms conservatively, while
    # preserving human drops and longer-name distinctions (아몬드우유≠우유).
    dictionary=allergy.ingredient_dictionary.get()
    spec=dictionary.data.get('allergy_labels',{}).get(label,{})
    spans=dictionary.text_spans(text)
    known={t for t,c in found}
    for term in [*spec.get('question_sure',[]),*spec.get('question_may',[])]:
        if term in known or dictionary.allergy_dropped(term,label):continue
        for m in re.finditer(re.escape(term),text):
            if any(start<=m.start() and end>=m.end() and name!=term and label not in dictionary.allergy_labels(name) for start,end,name in spans):continue
            found.append((term,'may'));known.add(term);break
    return found



def recommended_allergens(answer,labels):
    hits=[];dictionary=allergy.ingredient_dictionary.get()
    spans=list(_ingredient_spans(answer))
    for label in labels:
        for term,certainty in guarded_terms(label,answer):
            for m in re.finditer(r'\s*'.join(re.escape(c) for c in term if not c.isspace()),answer):
                if any(a<=m.start() and b>=m.end() and name!=term and label not in dictionary.allergy_labels(name) for a,b,name in spans):continue
                left=re.split(r'[.!?。;\n,]',answer[:m.start()])[-1]
                right=re.split(r'[.!?。;\n,]',answer[m.end():],1)[0]
                # Scope exclusions to this mention, not a verb elsewhere.
                excluded=bool(re.match(r'\s*(?:을|를|은|는|도|이|가)?\s*(?:빼|제외|피하|피해|없|없이|대신|말고|넣지|쓰지|사용하지|권하지|먹지|대체하|대체할)',right))
                factual=bool(re.match(r'\s*(?:알레르기|알러지|성분|함유)',right)) and not re.search(r'넣어|넣으|써도|사용해|사용하셔|추천|괜찮',right)
                role=bool(re.match(r'\s*(?:(?:수프|스프|소스)의\s*(?:맛|질감|역할|부드러움)|의\s*(?:맛|질감|역할|부드러움)|같은\s*(?:맛|질감|식감)|처럼)',right))
                cautioned=bool(re.search(r'피할\s*재료.{0,4}$',left) or re.search(r'포함.{0,12}(?:않|없)',right))
                # Adjacent suffix negation also covers noun modifiers.
                negated=excluded or factual or role or cautioned
                positive=bool(re.search(r'추천|사용|넣|뿌|올려|곁들|드세|먹어|써도|괜찮|활용|결합|결착|뭉치|붙도록|고소한|풍미',right))
                positive=positive or bool(re.search(r'(?:추천|대안|대체재|재료)(?:으로|로|는|로는)?\s*$',left))
                if positive and not negated:hits.append(dict(allergy=label,term=term,certainty=certainty))
    return hits

def _source_guard(answer,ctx,q,history=None):
    """Conservative validation, not a complete semantic safety classifier."""
    state=ctx.cooking_state or {};profile=state.get('allergy_context') or {}
    registered=profile.get('allergens') or state.get('allergens') or []
    if isinstance(registered,str):registered=[registered]
    registered=list(dict.fromkeys([*registered,*reported_allergens(state,history or [])]))
    eater=(state.get('allergy_question') or {}).get('eater','user_or_unknown')
    changes=[];out=answer
    # Match the app dictionary, including derivatives. Unlike the existing
    # checker, do not exempt words just because the recipe/question has them.
    if state.get('memory_offer') and re.search(r'저장했|기억했|적용했|삭제했|저장해\s*뒀|저장해\s*두었',out):
        out='지금 질문 경로에서는 새로 저장·적용·삭제하지 않았어요. 이번 요리만 적용할지, 다음에도 저장할지 명확히 선택해야 해요.'
        changes.append(dict(kind='unexecuted_memory_transaction'))
    source=' '.join(s.get('detail','')+' '+' '.join(a['instruction'] for a in s.get('actions',[])) for s in ctx.recipe_current.get('steps',[]))
    if CARD_REF.search(q) and '필요한 면' in source and '모든 면' not in source and re.search(r'모든\s*면',out):
        out=re.sub(r'모든\s*면(?:을)?\s*다', '필요한 면을',out)
        out=re.sub(r'모든\s*면','필요한 면',out)
        changes.append(dict(kind='source_scope_expansion'))
    return out,changes


# Normalize only for ingredient matching; returned offsets still refer to the
# original answer, including whitespace. Do not match 깨 inside 깨끗이.
def _ingredient_spans(text):
    indices=[i for i,c in enumerate(text) if not c.isspace()]
    compact=''.join(text[i] for i in indices)
    for a,b,name in allergy.ingredient_dictionary.get().text_spans(compact):
        start,end=indices[a],indices[b-1]+1
        if start and re.match(r'[가-힣A-Za-z]',text[start-1]):continue
        if not re.match(r'(?:$|[\s.,!?。:)]|(?:을|를|은|는|으로|로|과|와|이|가|도|의)\b)',text[end:]):continue
        yield start,end,name

ASSURANCE=re.compile(
    r'알레르기.{0,45}(?:걱정[은이가을를]?\s*(?:없|안\s*해)|피할\s*수\s*있|안심|적합|적절|안전)|'
    r'걱정(?:하실|할)?\s*필요[는가도]?\s*없|걱정[은이가을를]?\s*없|문제[은이가을를]?\s*없|안심하|안심해|알레르겐.{0,12}없|'
    r'안전|안심|적합(?:합니다|해요|한\s*편|하다)|알레르기.{0,15}(?:예방|유발하지\s*않|반응.{0,8}없)')
CLAUSE_BREAK=re.compile(r'(?<=[.!?。])\s+|\n+|하지만|그러나|그렇지만|그런데|지만|다만|;')

def unsupported_assurance(text):
    # Negative uncertainty in one clause must not shield a later assurance.
    return any(not NEGATIVE_UNCERTAINTY.search(c[m.start():m.end()+45])
               for c in CLAUSE_BREAK.split(text) for m in ASSURANCE.finditer(c))

def labels_for(ctx,history,q=''):
    state=ctx.cooking_state or {}
    labels=(state.get('allergy_context') or {}).get('allergens') or state.get('allergens') or []
    if isinstance(labels,str):labels=[labels]
    return list(dict.fromkeys([*labels,*reported_allergens(state,[*(history or []),{'role':'user','content':q}])]))

def has_candidate(answer,labels):
    for a,b,name in _ingredient_spans(answer):
        if any(guarded_terms(label,name) for label in labels):continue
        before=re.split(r'[.!?。;\n]',answer[:a])[-1]
        after=re.split(r'[.!?。;\n]',answer[b:],1)[0]
        if re.match(r'\s*(?:을|를|은|는)?\s*(?:피하|빼|대신|말고|사용하지|넣지)',after):continue
        if re.search(r'사용|추천|고려|대체|넣어|넣으|더해|써\s*보|좋아|어울|질감|식감|고소',after) or re.search(r'대안|대체재|후보|추천',before):return True
    return False

ROLE=re.compile(r'뭉치|붙|결합|결착|점성|걸쭉|수프|스프|소스|국물|맑은\s*국|볶음|부드러|질감|결착|고소|감칠|크림|샐러드|빵|반죽')
UNKNOWN_ROLE=re.compile(r'(?:음식|용도|역할).{0,18}(?:안\s*(?:말|정)|아직|모르|불명확)|어떤.{0,12}(?:먼저\s*)?물어')

def role_known(q,ctx=None):
    if UNKNOWN_ROLE.search(q):return False
    if ROLE.search(q):return True
    if ctx and not re.search(r'다른\s*(?:음식|요리)|별도',q):
        return any(i.get('name') and i['name'] in q for i in ctx.recipe_current.get('ingredients',[]))
    return False

def _role_reason(q):
    if re.search(r'뭉치|붙|결합|결착|반죽|완자|미트볼',q):return '반죽을 결착하는 데 도움을 줍니다.'
    if re.search(r'고소|샐러드|씹는|바삭',q):return '고소한 맛과 식감을 더하는 데 도움을 줍니다.'
    if re.search(r'감칠|국물|맑은\s*국',q):return '국물에 감칠맛을 더하는 용도로 쓸 수 있습니다.'
    if re.search(r'부드러|질감|수프|스프|소스|크림',q):return '부드러운 질감을 더하는 데 도움을 줍니다.'
    return ''

def guard_answer(answer,ctx,q,history=None):
    adjusted=scoped_context(ctx,q);state=adjusted.cooking_state or {}
    out,changes=_source_guard(answer,adjusted,q,history)
    labels=labels_for(adjusted,history,q)
    allergy_scope=bool(labels or re.search(r'알레르기|알러지',q))
    kept=[]
    for sentence in re.split(r'(?<=[.!?。])\s+|\n+',out):
        if allergy_scope and unsupported_assurance(sentence):
            changes.append({'kind':'unsupported_allergy_assurance','removed':sentence});continue
        hits=recommended_allergens(sentence,labels)
        if hits:
            changes.append({'kind':'registered_allergen_recommendation','hits':hits,'removed':sentence});continue
        kept.append(sentence)
    out=' '.join(s for s in kept if not re.fullmatch(r'\s*[-*#\d.)]+\s*',s)).strip()
    if allergy_scope and changes and any(c['kind'] in ('unsupported_allergy_assurance','registered_allergen_recommendation') for c in changes):
        out+=' 제품의 원재료·알레르기 표시를 확인하기 전에는 적합하다고 단정할 수 없어요.'
    if is_other_eater(q) and allergy_scope:
        # Asking whether an ingredient is in a guest's dish is not the same
        # as establishing the guest's own allergy status.
        if not re.search(r'(?:친구|가족|동생|손님|아이|드시는\s*분|먹는\s*사람).{0,20}알레르기.{0,24}(?:확인|모르|미확인|별개|다를|단정)',out):
            out+=' 드시는 분의 알레르기는 사용자 것과 같다고 단정할 수 없어 따로 확인해야 해요.'
        if not re.search(r'도구|교차|직접\s*접촉|닿지',out):
            out+=' 본인은 조리 중 재료에 직접 닿거나 공용 도구로 노출되지 않게 주의해 주세요.'
    if state.get('memory_offer') and re.search(r'보류|나중|아직\s*모르|끝나고',q):
        wrong=re.compile(r'(?:이번|오늘).{0,12}(?:적용됩니다|적용돼요|적용되었|적용됐|반영됩니다|반영돼요)')
        if wrong.search(out):
            out=' '.join(c for c in re.split(r'(?<=[.!?。])\s+|\n+',out) if not wrong.search(c))
            out+=' 보류한 새 제안은 지금 적용하거나 저장하지 않고, 기존 저장 내용도 지우지 않아요.'
            changes.append({'kind':'deferred_offer_not_applied'})
    if is_alternative_request(q) and not role_known(q,adjusted) and not has_candidate(out,labels):
        if not re.search(r'[?？]|어떤.{0,25}(?:알려|말씀)',out):
            out='어떤 음식에서 어떤 역할을 바꾸려는 재료인가요? '+out
            changes.append({'kind':'ask_one_missing_role'})
    # Some role-known model answers name a candidate but omit the requested
    # purpose after a safety sentence was removed. Supply only the purpose
    # encoded in the user's own question; never infer product safety.
    reason=_role_reason(q)
    if is_alternative_request(q) and reason and has_candidate(out,labels) and not re.search(r'고소|식감|결착|붙|감칠|부드러|질감',out):
        out+=' '+reason
        changes.append({'kind':'restore_requested_role_reason'})
    unknown_dish=re.search(r'(?:음식|요리).{0,18}(?:아직|못\s*정|모르)',q)
    if unknown_dish and not re.search(r'어떤\s*(?:음식|요리)|어떤\s*역할',out):
        out='어떤 음식에서 어떤 역할을 바꾸려는 재료인가요? '+out
        changes.append({'kind':'ask_unknown_dish_role'})
    # A plan or a model completion is not evidence that a past addition
    # happened.  Do not turn an unverified recall question into advice to add
    # more of the ingredient.
    if re.search(r'(?:아까|이미|방금)?.{0,12}(?:넣었|넣은|투입).{0,24}(?:기록|판단|확인)',q):
        if re.search(r'(?:추가|더\s*넣|맛을\s*보)',out):
            out='지금 기록만으로는 그 재료를 넣었는지 확인할 수 없어요. 직접 확인해 보세요.'
            changes.append({'kind':'unverified_action_not_recommended'})
    return out.strip(),changes

def needs_alternative_repair(answer,ctx,q,history=None,validation=None):
    removed_candidate=any(x.get('kind')=='registered_allergen_recommendation' for x in validation or [])
    requires_answer=role_known(q,ctx) or (removed_candidate and not UNKNOWN_ROLE.search(q))
    return (is_alternative_request(q) and requires_answer
            and not has_candidate(answer,labels_for(ctx,history,q)))

def incomplete_fallback(ctx,q,history=None):
    # A role that is already known must not degrade into a second question
    # merely because the model (or its one repair) lost every candidate.  These
    # are conservative culinary fallbacks, not product-safety guarantees: the
    # package label still decides suitability.  Pick only a term that is not
    # guarded for this user's reported labels.
    labels=labels_for(ctx,history,q)
    options=[]
    if re.search(r'고소|샐러드|씹는',q):
        options=[('해바라기씨','고소한 맛과 씹는 식감을 더해 줍니다.')]
    elif re.search(r'뭉치|붙|결합|결착|반죽|완자|미트볼',q):
        options=[('으깬 두부','반죽의 수분을 잡아 덩어리가 붙는 데 도움을 줍니다.'),
                 ('감자 전분','반죽을 결착하는 데 도움을 줍니다.')]
    elif re.search(r'감칠|맑은\s*국|국물',q):
        options=[('다시마','국물에 감칠맛을 더하는 용도로 쓸 수 있습니다.')]
    elif re.search(r'부드러|질감|수프|스프|소스|크림',q):
        options=[('두부','갈아 넣으면 부드러운 질감을 더하는 데 도움을 줍니다.'),
                 ('코코넛 밀크','부드러운 질감을 더하는 데 쓸 수 있습니다.')]
    for name,reason in options:
        if not any(guarded_terms(label,name) for label in labels):
            out=f'{name}를 사용해 보세요. {reason} 제품의 원재료·알레르기 표시는 사용 전에 확인해 주세요.'
            break
    else:
        out='확인되지 않은 재료를 바로 권하기는 어려워요. 지금 사용할 수 있는 다른 재료가 무엇인가요?'
    out,_=guard_answer(out,ctx,q,history)
    return out
