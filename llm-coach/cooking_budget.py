"""Server-side, per-cooking admission and idempotency. No provider calls here.

UTF-8 text bytes and 4,096 tokens per <=960px image are conservative reservation
units for the current GPT-4o/Claude path, not a currency quotation. Unknown usage
retains its reservation. Fixed caps also limit calls, text, images and outputs.
"""
from contextvars import ContextVar
import hashlib
import json
import time
import uuid

from fastapi import HTTPException
from sqlalchemy import text
from app.database import CookingBudget, CookingCall

TOTAL = 160_000
QUESTION_RESERVE = 46_000
AUTO_RESERVE = 18_000
AUTO_CALLS = 8
QUESTION_CALLS = 16
ACTIVE = ContextVar('cooking_call_budget', default=None)


def error(code, message, status=429):
    return HTTPException(status, detail={'code': code, 'message': message})


def status(db, session_id):
    row = db.get(CookingBudget, session_id)
    spent = row.spent + row.reserved if row else 0
    autos = row.auto_calls if row else 0
    questions = row.question_calls if row else 0
    return {'limit_units': TOTAL, 'used_units': spent,
            'auto_calls_used': autos, 'auto_call_limit': AUTO_CALLS,
            'question_calls_used': questions, 'question_call_limit': QUESTION_CALLS,
            'auto_remaining': max(0, min(AUTO_CALLS-autos, (TOTAL-spent-QUESTION_RESERVE)//AUTO_RESERVE)),
            'questions_remaining': max(0, min(QUESTION_CALLS-questions, (TOTAL-spent)//QUESTION_RESERVE)),
            'pending': bool(row and row.pending_key), 'interval_seconds': 8,
            'accounting': 'conservative_reservation; actual_tokens_when_available; not_currency'}


def mark_dispatched():
    current = ACTIVE.get()
    if current is not None:
        current['dispatched'] = True


def usage_record(usage):
    current = ACTIVE.get()
    if current is not None:
        current['usage'] = dict(usage)
        current['pending_provider'] = False


def input_size(system, content, history):
    parts = [{'type': 'text', 'text': content}] if isinstance(content, str) else content
    text_bytes = len(system.encode('utf-8'))
    images = 0
    for part in parts:
        if part.get('type') in ('image', 'input_image'):
            images += 1
        else:
            text_bytes += len(str(part.get('text', '')).encode('utf-8'))
    text_bytes += len(json.dumps(history or [], ensure_ascii=False).encode('utf-8'))
    return text_bytes, images


def bound_payload(system, content, history, max_tokens):
    """Enforce before provider dispatch; never count base64 as text tokens."""
    current = ACTIVE.get()
    if current is None:
        return max_tokens
    text_bytes, images = input_size(system, content, history)
    output = min(max_tokens, 1200)
    # 질문의 하드 한도. 줄일 수 있는 맥락(옛 대화·본 장면)은 cooking_dialogue.fit_context가 24,000바이트까지 먼저 덜어 낸다.
    # 레시피·지식 같은 덜어 낼 수 없는 부분만으로 24,000을 넘는 긴 레시피(대체 적용본 등)는 이 한도 안이면 보낸다(아래 units 검사가 실제 비용 상한).
    cap = 12_000 if current['kind'] == 'vision' else 36_000
    if images > (1 if current['kind'] == 'vision' else 5) or text_bytes > cap:
        if not current.get('allocated_units'):current['dispatched'] = False
        raise error('input_budget', '질문에 필요한 내용이 너무 많아요. 지금 궁금한 부분을 짧게 말씀해 주세요.', 413)
    units=text_bytes + images * 4096 + output + 200
    if current.get('allocated_units',0)+units > current['reservation']:
        if not current.get('allocated_units'):current['dispatched'] = False
        raise error('input_budget', '이번 질문의 입력 한도를 넘었어요. 질문을 나눠 주세요.', 413)
    current['allocated_units']=current.get('allocated_units',0)+units
    current['pending_provider']=True
    return output


def execute(factory, session_id, kind, request_id, payload, callback):
    key = f'{session_id}:{kind}:{request_id or uuid.uuid4().hex}'
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    reservation = AUTO_RESERVE if kind == 'vision' else QUESTION_RESERVE
    now = time.time()
    with factory() as db:
        # This project uses SQLite. One short write transaction covers read + reserve.
        db.execute(text('BEGIN IMMEDIATE'))
        existing = db.get(CookingCall, key)
        if existing:
            if existing.fingerprint != fingerprint:
                raise error('request_conflict', '같은 요청 번호의 내용이 달라졌어요.', 409)
            if existing.status == 'done':
                result = json.loads(existing.result_json)
                result['budget'] = status(db, session_id)
                return result
            raise error('request_pending' if existing.status == 'pending' else 'request_failed',
                        '이 질문은 이미 처리 중이에요.' if existing.status == 'pending' else '처리하지 못한 질문이에요. 다시 질문해 주세요.', 409)
        row = db.get(CookingBudget, session_id)
        if row is None:
            row = CookingBudget(session_id=session_id, spent=0, reserved=0, auto_calls=0,
                                question_calls=0, last_auto_at=0)
            db.add(row)
        if row.pending_key:
            pending = db.get(CookingCall, row.pending_key)
            if pending and now - pending.created_at > 90:
                # A crashed worker's unknown usage stays charged; do not refund.
                row.spent += pending.reserved
                row.reserved = max(0, row.reserved - pending.reserved)
                pending.charged, pending.status = pending.reserved, 'unknown'
                row.pending_key = None
            else:
                raise error('request_busy', '앞선 질문을 마무리하고 있어요. 잠시만 기다려 주세요.')
        def deny(code, message):
            # Persist crash recovery without unlocking between the check and a new reservation.
            db.commit()
            raise error(code, message)
        if kind == 'vision' and (row.auto_calls >= AUTO_CALLS or row.spent + reservation > TOTAL - QUESTION_RESERVE):
            deny('auto_budget', '자동 확인은 잠시 쉬고 있어요. 궁금한 것은 말로 물어보세요.')
        if kind == 'vision' and now - row.last_auto_at < 8:
            deny('observation_interval', '다음 화면 확인을 기다리고 있어요.')
        if row.spent + reservation > TOTAL or (kind != 'vision' and row.question_calls >= QUESTION_CALLS):
            deny('session_budget', '이번 요리의 AI 이용 한도에 도달했어요. 카드와 타이머는 계속 쓸 수 있어요.')
        previous_auto_at = row.last_auto_at
        row.reserved += reservation
        row.pending_key = key
        if kind == 'vision':
            row.auto_calls += 1
            row.last_auto_at = now
        else:
            row.question_calls += 1
        db.add(CookingCall(key=key, session_id=session_id, fingerprint=fingerprint, kind=kind,
                           status='pending', reserved=reservation, charged=0, created_at=now))
        db.commit()
    current = {'kind': kind, 'reservation': reservation, 'dispatched': False, 'usage': {}}
    token = ACTIVE.set(current)
    result = None
    try:
        result = callback()
        return result
    finally:
        ACTIVE.reset(token)
        usage = current['usage']
        known = not current.get('pending_provider') and all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in ('input_tokens', 'output_tokens'))
        charged = sum(usage[k] for k in ('input_tokens', 'output_tokens')) if known else reservation if current['dispatched'] else 0
        with factory() as db:
            db.execute(text('BEGIN IMMEDIATE'))
            row, call = db.get(CookingBudget, session_id), db.get(CookingCall, key)
            # Expired reservations were already conservatively accounted for.
            if call.status == 'pending':
                row.reserved = max(0, row.reserved - reservation)
                row.spent += charged
                if not current['dispatched']:
                    if kind == 'vision':
                        row.auto_calls -= 1
                        row.last_auto_at = previous_auto_at
                    else: row.question_calls -= 1
                if row.pending_key == key: row.pending_key = None
                call.charged = charged
                call.status = 'done' if result is not None else 'failed'
                call.result_json = json.dumps(result, ensure_ascii=False) if result is not None else None
            db.flush()
            if result is not None:
                result['budget'] = status(db, session_id)
            db.commit()
