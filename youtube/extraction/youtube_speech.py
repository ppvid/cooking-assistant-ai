"""Local Whisper worker: segment rejection and disagreement-aware quantities.

Run with the Python that has faster-whisper. JSON stdout; no cloud service.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import re

try:
    from .asr_quantities import NUMERIC, quantities, signatures, mask_quantities
except ImportError:  # Direct subprocess entry point, outside the backend venv.
    from asr_quantities import NUMERIC, quantities, signatures, mask_quantities

POLICY='speech-quantity-v4'


def quantity_recheck(primary,secondary):
    """Only positive, aligned disagreement blocks a value; missing text is not one."""
    before,after=quantities(primary),quantities(secondary)
    old=collections.defaultdict(list);new=collections.defaultdict(list)
    for q in before:old[q['unit']].append(q)
    for q in after:new[q['unit']].append(q)
    blocked=[]
    for measure,items in old.items():
        others=new[measure]
        if len(items)!=len(others):continue
        for a,b in zip(items,others):
            if a['value'] is not None and b['value'] is not None and (a['value'],a['high'])!=(b['value'],b['high']):blocked.append(a)
    safe=primary
    for q in sorted(blocked,key=lambda q:q['start'],reverse=True):safe=safe[:q['start']]+'[분량 확인 필요]'+safe[q['end']:]
    return dict(sanitized=safe,blocked=bool(blocked),blocked_quantities=blocked,
                stable=bool(before) and signatures(primary)==signatures(secondary) and all(q['value'] is not None for q in before))


def repetitive(text):
    tokens=re.findall(r'[가-힣A-Za-z0-9]+',text)
    if len(tokens)<6:return False
    for size in (1,2,3):
        grams=[tuple(tokens[i:i+size]) for i in range(len(tokens)-size+1)]
        if max(collections.Counter(grams).values(),default=0)>=max(4,math.ceil(len(grams)*.6)):return True
    return False


def segment_reason(segment,duration):
    start,end=segment['start'],segment['end'];text=segment['text']
    if not text.strip():return 'empty'
    if start<0 or start>=duration or end<=start:return 'invalid_time'
    if segment['avg_logprob'] < -1.0:return 'low_likelihood'
    if segment['compression_ratio'] > 2.4 or repetitive(text):return 'repetition'
    if re.fullmatch(r'(?:안녕하세요|감사합니다|고맙습니다|시청해\s*주셔서\s*감사합니다|구독과?\s*좋아요(?:\s*부탁드립니다)?)[.!?\s]*',text):return 'greeting_only'
    # A long pause inside a valid utterance is not evidence of missing speech.
    return None


def decode(model,audio,**kwargs):
    segments,info=model.transcribe(audio,language='ko',vad_filter=True,**kwargs)
    result=[]
    for s in segments:
        result.append(dict(start=s.start,end=s.end,text=s.text.strip(),avg_logprob=s.avg_logprob,
            no_speech_prob=s.no_speech_prob,compression_ratio=s.compression_ratio,
            words=[dict(start=w.start,end=w.end,word=w.word,probability=w.probability) for w in (s.words or [])]))
    return result,info


def transcribe_audio(model,path):
    from faster_whisper.audio import decode_audio
    audio=decode_audio(str(path),sampling_rate=16000);duration=len(audio)/16000
    # Keep the deployed decoding defaults. Word timing is obtained only on retries.
    primary,info=decode(model,audio)
    kept=[];rejected=[];uncertain=[];retries=[]
    for index,s in enumerate(primary):
        reason=segment_reason(s,duration)
        if reason:
            rejected.append(dict(s,reason=reason));continue
        # Recheck a surrounding utterance, not an isolated number or a text prompt.
        if NUMERIC.search(s['text']):
            a=max(0,s['start']-1);b=min(duration,max(s['end']+1,a+8))
            ss,_=decode(model,audio[round(a*16000):round(b*16000)],temperature=0.,condition_on_previous_text=False,word_timestamps=True)
            second=''.join(w['word'] for x in ss if not segment_reason(x,b-a) for w in x['words']
                           if s['start']-.2 <= a+(w['start']+w['end'])/2 <= s['end']+.2).strip()
            check=quantity_recheck(s['text'],second)
            before,after=signatures(s['text']),signatures(second)
            stable=check['stable']
            retries.append(dict(segment_index=index,start=a,end=b,primary=s['text'],secondary=second,
                                quantity_stable=stable,quantity_conflict=check['blocked'],primary_quantities=before,secondary_quantities=after))
            if not stable:
                uncertain.append(dict(start=s['start'],end=min(s['end'],duration),original=s['text'],secondary=second,
                    quantities=quantities(s['text']),blocked=check['blocked'],
                    reason='positive_quantity_conflict' if check['blocked'] else 'quantity_recheck_inconclusive'))
                s=dict(s,recipe_text=check['sanitized'],quantity_uncertain=True)
        kept.append(s)
    text=' '.join(s['text'] for s in kept)
    return dict(policy=POLICY,text=text,recipe_text=' '.join(s.get('recipe_text',s['text']) for s in kept),
        raw_text=' '.join(s['text'] for s in primary),duration=duration,
        segments=kept,rejected_segments=rejected,quantity_checks=retries,uncertain_quantities=uncertain,
        no_speech_or_unusable=not bool(text.strip()),model_unchanged=True,no_training=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('audio',type=Path);parser.add_argument('model');args=parser.parse_args()
    from faster_whisper import WhisperModel
    model=WhisperModel(args.model,device='cpu',compute_type='int8',cpu_threads=4)
    print(json.dumps(transcribe_audio(model,args.audio),ensure_ascii=False))
