"""Conservative Korean quantity matching. Never infer a missing spoken value."""
from fractions import Fraction
import re
import unicodedata

NATIVE={'한':1,'하나':1,'두':2,'둘':2,'세':3,'셋':3,'네':4,'넷':4,'다섯':5,'여섯':6,'일곱':7,'여덟':8,'아홉':9,'열':10,'스무':20,'스물':20}
DIGITS={'영':0,'공':0,'일':1,'이':2,'삼':3,'사':4,'오':5,'육':6,'칠':7,'팔':8,'구':9}
NUM=r'(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|한두|두세|서너|'+ '|'.join(sorted(NATIVE,key=len,reverse=True))+r'|[영공일이삼사오육칠팔구십백천]+|반)'
VALUE=rf'(?:{NUM}\s*분의\s*{NUM}|\d+\s*/\s*\d+|{NUM})'
UNITS=r'(?:작은\s*술|큰\s*술|작은\s*스푼|큰\s*스푼|티스푼|숟가락|스푼|수저|kg|mg|ml|cm|mm|리터|꼬집|공기|봉지|마리|토막|줄기|큰술|작은술|개|대|컵|장|줄|톨|알|쪽|줌|봉|모|근|통|팩|g|L|l|분(?!의)|초|시간|tsp|tbsp|T|t)'
QUANTITY=re.compile(rf'(?P<value>{VALUE})(?:\s*(?:에서|~|∼|–|-)\s*(?P<high>{VALUE}))?\s*(?P<unit>{UNITS})(?P<half>\s*반)?')
NUMERIC=re.compile(r'\d|[한두세네다섯여섯일이삼사오육칠팔구십반]\s*(?:분의|큰술|작은술|스푼|수저|숟가락|컵|개|대|분|초)')


def number(value):
    s=re.sub(r'\s+','',value).replace(',','')
    if '분의' in s:
        a,b=s.split('분의');return number(b)/number(a)
    if '/' in s:
        a,b=s.split('/');return Fraction(int(a),int(b))
    if s=='반':return Fraction(1,2)
    if s in NATIVE:return Fraction(NATIVE[s])
    if re.fullmatch(r'\d+(?:\.\d+)?',s):return Fraction(s)
    if s in DIGITS:return Fraction(DIGITS[s])
    if re.fullmatch(r'[일이삼사오육칠팔구십백천]+',s):
        total=current=0
        for c in s:
            if c in DIGITS:current=DIGITS[c]
            else:total+=(current or 1)*{'십':10,'백':100,'천':1000}[c];current=0
        return Fraction(total+current)
    raise ValueError('ambiguous number')


def unit(value):
    s=re.sub(r'\s+','',value)
    # Only lexical equivalents; do not convert spoons/cups into ml or grams.
    return {'숟가락':'스푼','수저':'스푼','큰스푼':'큰술','작은스푼':'작은술','티스푼':'작은술','tsp':'작은술','tbsp':'큰술','T':'큰술','t':'작은술','L':'리터','l':'리터','봉지':'봉'}.get(s,s)


def quantities(text):
    text=unicodedata.normalize('NFC',text);out=[]
    for m in QUANTITY.finditer(text):
        try:
            value=number(m['value']);high=number(m['high']) if m['high'] else value
            if m['half']:value+=Fraction(1,2);high+=Fraction(1,2)
        except (ValueError,ZeroDivisionError):
            value=high=None
        out.append(dict(start=m.start(),end=m.end(),text=m.group(),value=str(value) if value is not None else None,
                        high=str(high) if high is not None else None,unit=unit(m['unit'])))
    return out


def signatures(text):
    return [(q['value'],q['high'],q['unit']) for q in quantities(text)]


def mask_quantities(text):
    # A disagreement is an unknown, never a guessed/averaged replacement.
    return QUANTITY.sub('[분량 확인 필요]',text)


def quantity_supported(name,amount,text):
    """Require an exact rational value/unit next to this ingredient, not elsewhere."""
    expected=signatures(amount)
    if len(expected)!=1 or expected[0][0] is None:return False
    compact=lambda s:re.sub(r'\s+','',unicodedata.normalize('NFC',s))
    name=compact(name)
    if not name:return False
    # Remove only preparation adjectives, without merging different ingredients.
    names=[name]
    for prefix in ['다진','썬','잘게썬','굵게썬','데친','불린']:
        if name.startswith(prefix) and len(name)>len(prefix):names.append(name[len(prefix):])
    for line in re.split(r'[\n!?。;]|(?<!\d)\.|\.(?!\d)',text):
        for q in quantities(line):
            if (q['value'],q['high'],q['unit'])!=expected[0]:continue
            before=compact(line[:q['start']]).rstrip('(:：=');after=compact(line[q['end']:])
            for n in names:
                if re.search(re.escape(n)+r'(?:은|는|을|를|이|가)?(?:약|한|대략)?$',before):return True
                if re.match(r'(?:의)?'+re.escape(n)+r'(?:은|는|을|를|이|가|$)',after):return True
    return False
