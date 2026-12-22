#!/usr/bin/env python3
"""GPT-SoVITS(v2Pro) 죠리 목소리 학습을 WebUI 없이 돌린다. GPT-SoVITS 폴더 안에서 실행한다.

webui.py의 버튼이 하는 일을 그대로 옮겼다(엔진 커밋 48b1a01 기준).
  prepare : 1A 글자→음소(1-get-text) · 1B 음성 특징(2-get-hubert-wav32k, 2-get-sv) · 1C 의미 토큰(3-get-semantic)
  sovits  : 1Ba SoVITS 학습(s2_train.py)
  gpt     : 1Bb GPT 학습(s1_train.py)
  test    : 새로 학습한 모델로 시험 문장을 합성해 wav로 저장

설정은 환경 변수로 받는다.
  JORI_LIST, JORI_WAVS   학습 목록(이름|jori|ko|문장)과 음성 폴더   (필수)
  JORI_EXP               실험 이름(기본 jori2)
  JORI_SOVITS_EPOCHS=8, JORI_GPT_EPOCHS=15, JORI_BATCH(기본: GPU 메모리GB의 절반, WebUI와 같음)
  JORI_S2G, JORI_S2D, JORI_S1  기본 모델 경로(기본: pretrained_models 안의 v2Pro 기본 모델)
  JORI_REF, JORI_REF_TEXT      test에 쓸 참조 음성과 그 문장, JORI_TEST_OUT 저장 폴더
"""
import glob
import json
import os
import re
import subprocess
import sys

import torch
import yaml

VERSION = "v2Pro"
EXP = os.environ.get("JORI_EXP", "jori2")
OPT = f"logs/{EXP}"
PY = sys.executable
PRE = "GPT_SoVITS/pretrained_models"
CUDA = torch.cuda.is_available()
IS_HALF = CUDA                                     # T4는 fp16(WebUI와 같다), 맥 CPU 시험에서는 fp32
S2G = os.environ.get("JORI_S2G", f"{PRE}/v2Pro/s2Gv2Pro.pth")
S2D = os.environ.get("JORI_S2D", f"{PRE}/v2Pro/s2Dv2Pro.pth")
S1 = os.environ.get("JORI_S1", f"{PRE}/s1v3.ckpt")
BERT = f"{PRE}/chinese-roberta-wwm-ext-large"
HUBERT = f"{PRE}/chinese-hubert-base"
SV = f"{PRE}/sv/pretrained_eres2netv2w24s4ep4.ckpt"
S2_CONFIG = f"GPT_SoVITS/configs/s2{VERSION}.json"
# WebUI는 site-packages에 users.pth를 써서 이 폴더들을 모듈 경로에 넣는다. 여기서는 PYTHONPATH로 같은 일을 한다.
HERE = os.getcwd()
PATHS = [HERE, f"{HERE}/GPT_SoVITS/BigVGAN", f"{HERE}/tools", f"{HERE}/tools/asr", f"{HERE}/GPT_SoVITS", f"{HERE}/tools/uvr5"]
BASE_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(PATHS + [os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}


def batch_size():
    if os.environ.get("JORI_BATCH"):
        return int(os.environ["JORI_BATCH"])
    if not CUDA:
        return 2
    gb = int(torch.cuda.get_device_properties(0).total_memory / 1024**3 + 0.4)
    return max(1, gb // 2)


def run(script, extra_env):
    env = {**BASE_ENV, "version": VERSION, "is_half": str(IS_HALF), "i_part": "0", "all_parts": "1",
           "_CUDA_VISIBLE_DEVICES": "0", **extra_env}
    print(f"\n▶ {script}", flush=True)
    subprocess.run([PY, "-s", script], env=env, check=True)


def lines(path):
    if not os.path.exists(path):
        return []
    return [l for l in open(path, encoding="utf8").read().strip("\n").split("\n") if l.strip()]


def prepare():
    inp_text, inp_wav_dir = os.environ["JORI_LIST"], os.environ["JORI_WAVS"]
    want = len(lines(inp_text))
    os.makedirs(OPT, exist_ok=True)
    base = {"inp_text": inp_text, "inp_wav_dir": inp_wav_dir, "exp_name": EXP, "opt_dir": OPT}

    path_text = f"{OPT}/2-name2text.txt"
    if len(lines(path_text)) < 2:                                   # 1A
        run("GPT_SoVITS/prepare_datasets/1-get-text.py", {**base, "bert_pretrained_dir": BERT})
        part = f"{OPT}/2-name2text-0.txt"
        opt = lines(part)
        os.remove(part)
        open(path_text, "w", encoding="utf8").write("\n".join(opt) + "\n")
        assert opt, "1A 실패: 2-name2text.txt가 비었어요"

    run("GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py", {**base, "cnhubert_base_dir": HUBERT, "sv_path": SV})   # 1B
    run("GPT_SoVITS/prepare_datasets/2-get-sv.py", {**base, "cnhubert_base_dir": HUBERT, "sv_path": SV})

    path_semantic = f"{OPT}/6-name2semantic.tsv"
    if not os.path.exists(path_semantic) or os.path.getsize(path_semantic) < 31:   # 1C
        run("GPT_SoVITS/prepare_datasets/3-get-semantic.py",
            {"inp_text": inp_text, "exp_name": EXP, "opt_dir": OPT, "pretrained_s2G": S2G, "s2config_path": S2_CONFIG})
        part = f"{OPT}/6-name2semantic-0.tsv"
        opt = ["item_name\tsemantic_audio"] + lines(part)
        os.remove(part)
        open(path_semantic, "w", encoding="utf8").write("\n".join(opt) + "\n")

    got = {
        "목록": want,
        "2-name2text": len(lines(path_text)),
        "4-cnhubert": len(glob.glob(f"{OPT}/4-cnhubert/*.pt")),
        "5-wav32k": len(glob.glob(f"{OPT}/5-wav32k/*.wav")),
        "7-sv_cn": len(glob.glob(f"{OPT}/7-sv_cn/*.pt")),
        "6-name2semantic": len(lines(path_semantic)) - 1,
    }
    print("\n데이터 준비 결과:", json.dumps(got, ensure_ascii=False))
    short = {k: v for k, v in got.items() if v < want}
    assert not short, f"빠진 조각이 있어요: {short} (목록 {want}개)"
    print("✅ 데이터 준비 완료")


def sovits():
    epochs = int(os.environ.get("JORI_SOVITS_EPOCHS", "8"))
    data = json.load(open(S2_CONFIG))
    bs = batch_size()
    if not IS_HALF:
        data["train"]["fp16_run"] = False
        bs = max(1, bs // 2) if not os.environ.get("JORI_BATCH") else bs
    data["train"].update({
        "batch_size": bs, "epochs": epochs, "text_low_lr_rate": 0.4,
        "pretrained_s2G": S2G, "pretrained_s2D": S2D,
        "if_save_latest": True, "if_save_every_weights": True,
        "save_every_epoch": int(os.environ.get("JORI_SOVITS_SAVE_EVERY", "4")),
        "gpu_numbers": "0", "grad_ckpt": False, "lora_rank": "32",
    })
    data["model"]["version"] = VERSION
    data["data"]["exp_dir"] = data["s2_ckpt_dir"] = OPT
    data["save_weight_dir"] = f"SoVITS_weights_{VERSION}"
    data["name"] = EXP
    data["version"] = VERSION
    os.makedirs(f"{OPT}/logs_s2_{VERSION}", exist_ok=True)
    os.makedirs("TEMP", exist_ok=True)
    os.makedirs(data["save_weight_dir"], exist_ok=True)
    json.dump(data, open("TEMP/tmp_s2.json", "w"))
    print(f"SoVITS 학습: {epochs}에포크, 배치 {bs}, fp16 {data['train']['fp16_run']}", flush=True)
    subprocess.run([PY, "-s", "GPT_SoVITS/s2_train.py", "--config", "TEMP/tmp_s2.json"], env=BASE_ENV, check=True)
    print("✅ SoVITS 학습 끝:", sorted(glob.glob(f"{data['save_weight_dir']}/{EXP}_e*.pth")))


def gpt():
    epochs = int(os.environ.get("JORI_GPT_EPOCHS", "15"))
    data = yaml.load(open("GPT_SoVITS/configs/s1longer-v2.yaml"), Loader=yaml.FullLoader)
    bs = batch_size()
    if not IS_HALF:
        data["train"]["precision"] = "32"
        bs = max(1, bs // 2) if not os.environ.get("JORI_BATCH") else bs
    data["train"].update({
        "batch_size": bs, "epochs": epochs,
        "save_every_n_epoch": int(os.environ.get("JORI_GPT_SAVE_EVERY", "5")),
        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
        "half_weights_save_dir": f"GPT_weights_{VERSION}", "exp_name": EXP,
    })
    data["pretrained_s1"] = S1
    data["train_semantic_path"] = f"{OPT}/6-name2semantic.tsv"
    data["train_phoneme_path"] = f"{OPT}/2-name2text.txt"
    data["output_dir"] = f"{OPT}/logs_s1_{VERSION}"
    os.makedirs(f"{OPT}/logs_s1", exist_ok=True)
    os.makedirs("TEMP", exist_ok=True)
    os.makedirs(data["train"]["half_weights_save_dir"], exist_ok=True)
    yaml.dump(data, open("TEMP/tmp_s1.yaml", "w"), default_flow_style=False)
    env = {**BASE_ENV, "_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"}
    print(f"GPT 학습: {epochs}에포크, 배치 {bs}, precision {data['train']['precision']}", flush=True)
    subprocess.run([PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", "TEMP/tmp_s1.yaml"], env=env, check=True)
    print("✅ GPT 학습 끝:", sorted(glob.glob(f"{data['train']['half_weights_save_dir']}/{EXP}-e*.ckpt")))


def latest(pattern, rx):
    files = glob.glob(pattern)
    assert files, f"모델 파일이 없어요: {pattern}"
    return max(files, key=lambda f: int(re.search(rx, os.path.basename(f)).group(1)))


TEST_SENTENCES = [
    "안녕하세요. 저는 죠리예요. 같이 요리해 봐요.",
    "양파가 투명해질 때까지 중불에서 볶아주세요.",
    "수고하셨어요. 정말 잘 만드셨어요.",
]


def test():
    sys.path[:0] = PATHS
    import numpy as np
    import soundfile as sf
    from TTS_infer_pack.TTS import TTS, TTS_Config

    sovits_w = latest(f"SoVITS_weights_{VERSION}/{EXP}_e*_s*.pth", r"_e(\d+)_s")
    gpt_w = latest(f"GPT_weights_{VERSION}/{EXP}-e*.ckpt", r"-e(\d+)\.ckpt")
    print("시험 합성:", sovits_w, gpt_w)
    tts = TTS(TTS_Config({"custom": {
        "device": "cuda" if CUDA else "cpu", "is_half": False, "version": VERSION,
        "bert_base_path": BERT, "cnhubert_base_path": HUBERT, "t2s_weights_path": gpt_w, "vits_weights_path": sovits_w}}))
    out = os.environ.get("JORI_TEST_OUT", "jori_test")
    os.makedirs(out, exist_ok=True)
    for i, text in enumerate(TEST_SENTENCES, 1):
        params = {"text": text, "text_lang": "ko", "ref_audio_path": os.environ["JORI_REF"], "prompt_text": os.environ["JORI_REF_TEXT"],
                  "prompt_lang": "ko", "top_k": 15, "top_p": 1, "temperature": 1, "text_split_method": "cut5", "batch_size": 1,
                  "speed_factor": 1.0, "fragment_interval": 0.3, "seed": 1234, "parallel_infer": False, "repetition_penalty": 1.35}
        chunks, sr = [], 32000
        for sr, audio in tts.run(params):
            chunks.append(audio)
        sf.write(f"{out}/test_{i}.wav", np.concatenate(chunks), sr)
        print(f"  {out}/test_{i}.wav  {text}")


if __name__ == "__main__":
    {"prepare": prepare, "sovits": sovits, "gpt": gpt, "test": test}[sys.argv[1]]()
