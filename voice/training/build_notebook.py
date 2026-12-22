#!/usr/bin/env python3
"""jori_voice_train.ipynb를 만든다. 학습 스크립트(jori_train.py)는 맥에서 시험한 파일을 그대로 넣는다.

  python3 output/voice/rec2/colab/build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "48b1a0169a28582a8984402f82cf438d3bfa6aca"   # 맥 합성 엔진(output/voice/gpt-sovits-mac)과 같은 버전


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# 죠리 목소리 학습 (GPT-SoVITS v2Pro, WebUI 없이)

위에서부터 셀을 하나씩 ▶ 실행하면 돼요. 클릭할 화면은 없어요.

1. **먼저** 메뉴 `런타임 → 런타임 유형 변경 → T4 GPU`를 고르세요.
2. 학습 데이터 `jori2_dataset.zip`은 Google Drive의 `내 드라이브/jori_voice_v3/`에 올려 두면 자동으로 가져와요. 없으면 2번 셀에서 파일을 고르라고 물어봐요.
3. 걸리는 시간: 설치 15~20분, 데이터 준비 2분, SoVITS 학습 10분 안팎, GPT 학습 10분 안팎(T4 기준).
4. 결과는 Drive `내 드라이브/jori_voice_v3/`에 저장돼요. 맥으로는 `jori2_e8_s*.pth`와 `jori2-e15.ckpt` 두 개를 옮기면 돼요.
5. 중간에 런타임이 끊기면 `런타임 → 런타임 연결 해제 및 삭제` 뒤 1번 셀부터 다시 하세요.
"""),
    md("""
## 1. GPT-SoVITS 설치 (15~20분, 한 번만)

conda는 Colab 자체 파이썬과 따로(`/content/miniforge`) 설치해요. Colab 파이썬 위에 덮어 설치하면 설치 도중 런타임이 죽을 수 있어서예요.
엔진은 맥에서 쓰는 것과 같은 버전으로 받고, 지난번 함정이었던 torch·torchaudio 버전 어긋남을 2.8.0으로 맞춰요. 이미 설치돼 있으면 건너뛰어요.
"""),
    code(f"""
%%writefile /content/setup.sh
set -e
nvidia-smi -L || {{ echo "GPU가 없어요. 런타임 → 런타임 유형 변경에서 T4 GPU를 고르고 1번 셀부터 다시 해 주세요."; exit 1; }}
cd /content
if [ -f /content/GPT-SoVITS/.jori_ready ]; then echo "이미 설치돼 있어요. 다음 셀로 가세요."; exit 0; fi
if [ ! -x /content/miniforge/bin/conda ]; then
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /content/miniforge.sh
    bash /content/miniforge.sh -b -p /content/miniforge
    rm -f /content/miniforge.sh
fi
source /content/miniforge/bin/activate
if ! conda env list | awk '{{print $1}}' | grep -Fxq "GPTSoVITS"; then
    conda create -n GPTSoVITS python=3.10 -y -q
fi
conda activate GPTSoVITS
rm -rf GPT-SoVITS
git clone -q https://github.com/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS
git checkout -q {COMMIT}
bash install.sh --device CU126 --source HF
pip install -q torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip uninstall -y -q torchcodec || true
python -c "import torch, torchaudio; assert torch.cuda.is_available(); print('torch', torch.__version__, '/ torchaudio', torchaudio.__version__, '/ GPU', torch.cuda.get_device_name(0))"
for f in GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth GPT_SoVITS/pretrained_models/v2Pro/s2Dv2Pro.pth GPT_SoVITS/pretrained_models/s1v3.ckpt GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt; do
    [ -f "$f" ] || {{ echo "기본 모델이 없어요: $f"; exit 1; }}
done
touch .jori_ready
echo "✅ 설치 완료"
"""),
    code("!cd /content && bash setup.sh"),
    md("## 2. 학습 데이터 가져오기 (Drive 연결 허락 창이 한 번 떠요)"),
    code("""
import os, shutil, zipfile
from google.colab import drive, files

drive.mount('/content/drive')
SAVE = '/content/drive/MyDrive/jori_voice_v3'
os.makedirs(SAVE, exist_ok=True)
ZIP = f'{SAVE}/jori2_dataset.zip'
if not os.path.exists(ZIP):
    print('Drive에 jori2_dataset.zip이 없어요. 맥의 output/voice/rec2/jori2_dataset.zip을 골라 주세요.')
    uploaded = files.upload()
    shutil.copy(next(iter(uploaded)), ZIP)       # 다음에 다시 돌릴 때는 Drive에서 바로 가져와요
shutil.rmtree('/content/jori2', ignore_errors=True)
zipfile.ZipFile(ZIP).extractall('/content/jori2')
n = len(open('/content/jori2/dataset.list', encoding='utf8').read().strip().splitlines())
print(f'학습 문장 {n}개, 음성 파일 {len(os.listdir("/content/jori2/dataset"))}개')
"""),
    md("""
## 3. 학습 설정

숫자를 바꾸고 싶을 때만 고치세요. 기본값은 지난번 죠리 학습과 같아요(SoVITS 8, GPT 15).
"""),
    code("""
import os
os.environ.update({
    'JORI_EXP': 'jori2',                                  # 결과 파일 이름 앞부분
    'JORI_LIST': '/content/jori2/dataset.list',
    'JORI_WAVS': '/content/jori2/dataset',
    'JORI_SOVITS_EPOCHS': '8',
    'JORI_GPT_EPOCHS': '15',
    # 시험 합성에 쓸 기준 음성(2차 녹음 56번, 목소리 결이 맑은 조각)
    'JORI_REF': '/content/jori2/dataset/jori2_056.wav',
    'JORI_REF_TEXT': '싱거우면 소금을, 짜면 밥이나 물을 조금 더하면 돼요.',
    'JORI_TEST_OUT': '/content/jori_test',
})
print('설정 완료')
"""),
    md("## 4. 학습 스크립트 넣기 (WebUI 버튼이 하는 일을 그대로 옮긴 것)"),
    code("%%writefile /content/GPT-SoVITS/jori_train.py\n" + (HERE / "jori_train.py").read_text(encoding="utf-8")),
    md("## 5. 데이터 준비 (2분 안팎)\n\n마지막에 `✅ 데이터 준비 완료`가 나와야 해요. 숫자가 모자라면 멈추고 알려 줘요."),
    code("!cd /content/GPT-SoVITS && source /content/miniforge/bin/activate GPTSoVITS && python jori_train.py prepare"),
    md("## 6. SoVITS 학습 (목소리 결, 10분 안팎)\n\n끝에 `✅ SoVITS 학습 끝: [... jori2_e8_s....pth]`가 나와야 해요."),
    code("!cd /content/GPT-SoVITS && source /content/miniforge/bin/activate GPTSoVITS && python jori_train.py sovits"),
    md("## 7. GPT 학습 (말투·발음, 10분 안팎)\n\n끝에 `✅ GPT 학습 끝: [... jori2-e15.ckpt]`가 나와야 해요."),
    code("!cd /content/GPT-SoVITS && source /content/miniforge/bin/activate GPTSoVITS && python jori_train.py gpt"),
    md("## 8. 들어 보기\n\n새 모델로 예시 문장 3개를 합성해요. 여기서 바로 재생해 볼 수 있어요."),
    code("""
!cd /content/GPT-SoVITS && source /content/miniforge/bin/activate GPTSoVITS && python jori_train.py test
from IPython.display import Audio, display
for i in (1, 2, 3):
    display(Audio(f'/content/jori_test/test_{i}.wav'))
"""),
    md("## 9. Drive에 저장\n\n맥으로 옮길 파일은 `jori2_e8_s*.pth`(SoVITS)와 `jori2-e15.ckpt`(GPT)예요. 중간 저장본(e4, e5, e10)도 같이 넣어 둬요."),
    code("""
import glob, os, shutil
SAVE = '/content/drive/MyDrive/jori_voice_v3'
G = '/content/GPT-SoVITS'
outs = sorted(glob.glob(f'{G}/SoVITS_weights_v2Pro/jori2_e*.pth')) + sorted(glob.glob(f'{G}/GPT_weights_v2Pro/jori2-e*.ckpt'))
outs += sorted(glob.glob('/content/jori_test/*.wav'))
assert outs, '저장할 결과가 없어요. 6·7번 셀이 끝까지 돌았는지 확인해 주세요.'
for f in outs:
    shutil.copy(f, SAVE)
    print('Drive에 저장:', os.path.basename(f), f'{os.path.getsize(f) / 1e6:.0f}MB')
print('✅ 끝. Drive 내 드라이브/jori_voice_v3/ 에서 받으면 돼요.')
"""),
]

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4", "name": "jori_voice_train.ipynb"},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
    "cells": cells,
}
out = HERE / "jori_voice_train.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out, len(cells), "cells")
