"""GPT-4o text/vision adapter. Provider selection never silently falls back after failure."""
import os
import json

from app.services.cooking_metrics import record_usage


def provider():
    return os.getenv('COACH_PROVIDER', 'openai' if os.getenv('OPENAI_API_KEY') else 'anthropic').lower()


def is_configured():
    return bool(os.getenv({'openai': 'OPENAI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY'}.get(provider(), '')))


def generate(system, content, history=None, schema=None, max_tokens=1200):
    from app.services.coach import CoachUnavailable
    if not os.getenv('OPENAI_API_KEY'):
        raise CoachUnavailable('OPENAI_API_KEY 미설정')
    from openai import OpenAI
    model = os.getenv('OPENAI_MODEL', 'gpt-4o')
    from app.services.cooking_budget import bound_payload
    bounded_system = system + (json.dumps(schema.model_json_schema(), ensure_ascii=False) if schema else '')
    max_tokens = bound_payload(bounded_system, content, history, max_tokens)
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    converted = []
    for part in content:
        if part['type'] == 'text':
            converted.append({'type': 'input_text', 'text': part['text']})
        elif part['type'] == 'image':
            source = part['source']
            converted.append({'type': 'input_image', 'detail': 'auto',
                              'image_url': 'data:' + source['media_type'] + ';base64,' + source['data']})
    messages = [{'role': h['role'], 'content': h['content']} for h in (history or [])[-10:]]
    messages.append({'role': 'user', 'content': converted})
    with OpenAI(api_key=os.environ['OPENAI_API_KEY'], timeout=35, max_retries=0) as client:
        args = dict(model=model, instructions=system, input=messages,
                    max_output_tokens=max_tokens, store=False)
        if schema:
            response = client.responses.parse(**args, text_format=schema)
        else:
            response = client.responses.create(**args)
        record_usage(response, model)
        if response.status != 'completed':
            raise ValueError('Incomplete model response')
        if schema:
            if response.output_parsed is None:
                raise ValueError('No structured result')
            return response.output_parsed, model
        if not response.output_text.strip():
            raise ValueError('No answer returned')
        return response.output_text, model
