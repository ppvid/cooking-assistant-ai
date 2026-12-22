# Cooking assistant AI

요리 도우미 앱(졸업 프로젝트, 팀)에서 AI와 데이터에 해당하는 코드를 모은 발췌본입니다.

| 폴더 | 하는 일 |
|---|---|
| `youtube/dataset` | 요리 영상의 설명란과 자막을 맞춰 단계별 데이터셋을 만드는 도구 |
| `youtube/extraction` | 영상 자막이나 받아쓰기에서 재료와 순서 정리 |
| `voice/training` | 한국어 음성 추가 학습용 데이터 준비와 Colab 노트북 |
| `voice/synthesis` | 학습한 목소리로 합성, 잡음 제거, 음성 서버 |
| `llm-coach` | LLM 호출, 답변 검사, 사용량 제한 |

- API 키는 없습니다. `llm-coach/.env.example`을 `.env`로 복사해 직접 채웁니다.
- 녹음, 학습된 음성 모델, 영상 자막 원문은 권리 문제로 넣지 않았습니다.
- `llm-coach`와 `youtube/extraction/youtube_api.py`는 앱의 다른 파일을 불러오므로 단독으로 실행되지 않습니다.

## 발표자료
[docs/presentation.pdf](docs/presentation.pdf): 이름이 있는 표지와 공개하기 어려운 장은 뺐습니다.
