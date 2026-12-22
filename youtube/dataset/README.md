# 요리 유튜브 타임라인 데이터셋 (Phase 1)

설명란에 **타임스탬프 + 재료 목록**이 있는 한국어 요리 영상을 모아, 영상마다
`[시각 + 단계 설명 + 그 구간에서 말한 자막]` 정답셋(JSON)을 자동으로 만든다.

```
python3 pipeline.py run                 # 후보 수집 → 채널 선정 → 영상 확장 → 자막 → 정답셋
python3 pipeline.py discover            # 1단계만 (네트워크: yt-dlp)
python3 pipeline.py fetch               # 자막만 (youtube-transcript-api)
python3 pipeline.py build               # 정답셋만 다시 (네트워크 없음, 임계값 바꿔 재생성할 때)
python3 -m unittest test_desc_parser    # 설명란 파서 시험
```

필요: `yt-dlp`, `youtube-transcript-api` (>=1.0). 모든 단계는 `datasets/youtube-timeline/raw`에 캐시하므로
중단돼도 다시 `run` 하면 이어서 받는다.

## 옵션

| 옵션 | 뜻 |
|---|---|
| `--query "…"` (여러 번) | 기본 검색어 대신 쓸 검색어 |
| `--channel URL` (여러 번) | 반드시 포함할 채널(`@핸들` 또는 `/channel/UC…`). 이 채널은 통과율과 상관없이 영상을 늘린다 |
| `--video ID/URL` (여러 번) | 반드시 포함할 영상 |
| `--per-query N` / `--per-channel N` / `--max-candidates N` | 규모 조절 |
| `--manual-only` | 사람이 단 자막만 허용(기본은 자동 생성 자막도 허용하고 `transcript.type`에 구분 표시) |
| `--no-segments` | 단계마다 자막 줄 단위 구간을 넣지 않음(파일이 작아짐) |
| `--config 파일.json` | `pipeline.py`의 `DEFAULT_CONFIG` 값을 덮어쓰기(`filters` 임계값 포함) |

`YT_PROXY_URL=http://…` 을 주면 자막 요청을 프록시로 보낸다(YouTube가 IP를 막을 때).

## 단계

1. **타겟 채널 선정** — 검색어로 후보 영상을 모은 뒤 설명란을 읽어 `타임스탬프 단계 ≥4` 그리고 `재료 ≥3` 인 영상의 비율로
   채널을 고른다(`channels.json`에 채널별 통과율과 선정 여부 기록). 선정 채널은 최근 영상으로 늘리고,
   최종 판정은 영상 하나하나가 한다(채널이 좋아도 그 영상 설명이 안 맞으면 제외).
2. **자막** — 한국어 수동 자막 우선, 없으면 자동 생성. 텍스트·시작 시각·길이 그대로 저장. 자막이 꺼진 영상은 제외.
3. **정답셋** — 설명란 타임라인의 각 단계 구간 `[start, 다음 단계 start)`에 자막 줄을 가운데 시각 기준으로 배정.

## 산출물 (`datasets/youtube-timeline/`)

| 파일 | 내용 |
|---|---|
| `ground_truth/{video_id}.json`, `ground_truth.jsonl` | 품질 검사를 통과한 정답셋 |
| `rejected.jsonl` | 설명·자막은 있었지만 품질 검사에서 탈락한 영상과 사유 |
| `channels.json` | 채널별 조사 영상 수·통과 수·통과율·선정 여부 |
| `report.md`, `report.json` | 단계별 개수, 탈락 사유, 채널별 통과 수 |
| `raw/meta`, `raw/transcript` | 받은 원본 캐시 |

정답셋 한 건:

```jsonc
{
  "video_id": "…", "url": "…", "title": "…", "channel": "…", "duration": 44,
  "transcript": {"type": "manual | generated", "language": "ko", "n_snippets": 67, "chars": 1520},
  "ingredients": [{"name": "신김치", "amount": "1종이컵(160g)", "section": "필수 재료", "raw": "…"}],
  "description_steps": ["가위를 사용해 …"],          // 설명란의 "1. 2. 3." 조리 순서(있을 때, 참고용)
  "timeline": [{
    "index": 1, "start": 7, "end": 15, "start_ts": "00:07",
    "description": "대파, 베이컨 썰기",
    "kind": "step",                                  // step | intro | ingredients | outro
    "transcript_text": "그 구간 자막을 이어 붙인 글",
    "align_score": 0.5,                              // 설명의 단어가 그 구간(±5초) 자막에 나온 비율
    "segments": [{"start": 7.2, "duration": 2.1, "text": "…"}]
  }],
  "quality": {"n_steps": 6, "n_ingredients": 11, "transcript_coverage": 1.0, "mean_align": 0.44, "passed": true, "reasons": []}
}
```

## 품질 검사 (`filters`, 기본값)

`min_steps 4`(인트로·완성 제외) · `min_ingredients 3` · `min_transcript_coverage 0.6`(자막이 붙은 단계 비율) ·
`min_mean_align 0.15` · `max_duration 3600` · 설명란 한글 비율 ≥ 0.15. 바꾸려면 `--config`로 덮어쓰고 `build`만 다시 돌리면 된다.

## 알려진 한계

- 타임스탬프는 **설명란에 사람이 적은 것**만 쓴다. 번호만 있고 시각이 없는 설명("1. 2. 3.")은 `description_steps`로만 남기고 시각을 추정하지 않는다.
- 단계 이름이 "맛 좌우하는 재료 소개"처럼 요약형이면 `align_score`가 낮게 나온다. 점수는 정렬 오류 의심을 거르는 거친 지표다.
- 자동 생성 자막은 오인식·시차가 있다. 정확한 학습·평가에는 `transcript.type == "manual"`만 쓰는 것을 권한다.
- 재료·분량이 설명란이 아니라 고정 댓글에 있는 영상은 (사양대로) 제외된다. 재료 조건을 풀려면 `filters.min_ingredients`를 0으로.
- 저작권: 설명란·자막 텍스트는 각 채널 저작물이다. 내부 연구·모델 평가용으로 쓰고 재배포하지 않는다.

## 재료 파서 관리
파서 개선 이력은 [PARSER_CHANGELOG.md](PARSER_CHANGELOG.md). 재료 낱말 사전은 `ingredient_vocab.txt`(`build_vocab.py`로 생성),
사전 때문에 빠진 이름은 `python3 review_vocab.py`로 `datasets/youtube-timeline/vocab_review.tsv`에서 검수한다.
`python3 audit_ingredients.py`는 의심 재료 항목 비율을 잰다.
