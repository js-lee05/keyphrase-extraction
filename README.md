<div align="center">

# 🔑 Keyphrase Extraction

**과학 논문의 제목·초록에서 핵심 키프레이즈를 생성하고, 의미 중복을 줄여 재정렬하는 2단계 파이프라인**

논문 제목 + 초록 → SciBART 후보 생성 (Present · Absent) → 임베딩 기반 MMR 재순위 → Top-K 키프레이즈

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗-Transformers%20·%20Datasets-FFD21E)
![Model](https://img.shields.io/badge/Model-SciBART%20·%20SciBERT%20·%20MPNet-5A67D8)
![Demo](https://img.shields.io/badge/Demo-FastAPI%20·%20Streamlit-FF4B4B?logo=streamlit&logoColor=white)

### 🎬 [시연 영상 보기](assets/demo.mp4)

</div>

---

## 📌 소개

과학 문헌의 제목과 초록을 입력하면, 문서를 대표하는 키프레이즈를 자동으로 예측합니다.
본문에 그대로 등장하는 **Present KP**뿐 아니라, 본문에 없지만 문서를 대표하는 개념인 **Absent KP**까지 생성하고,
의미가 겹치는 후보를 줄여 **중요도 순의 다양한 키프레이즈 집합**을 만드는 것이 목표입니다.

> 단일 생성 모델의 Recall–Precision 트레이드오프를 **"대량 생성 → 의미 기반 재순위"** 2단계로 나눠 접근했습니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2026.04.02 ~ 2026.04.10 |
| 인원 | 5명 (데이터 파트 · 모델링 파트) |
| 데이터 | KP20k (학습·평가), Inspec (평가용 전처리) |
| 과제 | Present / Absent Keyphrase 생성 + Semantic Ranking + Diversity |

---

## ✨ 구현 내용

- **📊 EDA** — KP20k 구조·결측치·초록 길이·문서당 KP 개수·PRMU 비율·KP 길이 분포 분석
- **🧹 전처리 모듈** — 통계 기반 자동 임계값(IQR·95th percentile) 필터링, 수식·숫자 치환, 학습용/추론용 파이프라인, Arrow 저장
- **🧠 후보 생성 (SciBART)** — `uclanlp/scibart-large` 파인튜닝 후 Beam Search로 후보 생성, Present / Absent 분리
- **🔁 재순위 (KeyBERT + MMR)** — SciBERT · MPNet · MiniLM 임베딩으로 문서–후보 유사도 계산 후 MMR로 중복 제거
- **⚖️ Score Fusion** — SciBART 생성 순서(beam score proxy)와 코사인 유사도를 선형 결합
- **📏 평가** — P/R/F1@5, F1@M, Present·Absent 분리 F1, 다양성 지표 ILD, Success Rate
- **🖥️ 시연 데모** — FastAPI 추론 서버 + Streamlit UI, LLM 후처리(Ollama) 적용 전후 비교

---

## 🏗️ 파이프라인

```mermaid
flowchart LR
    IN["📄 입력<br/>title + abstract"]

    subgraph PRE["전처리"]
        direction TB
        P1["결측·이상치·중복 제거"]
        P2["#lt;formula#gt; · #lt;digit#gt; 치환<br/>공백 정규화"]
        P1 --> P2
    end

    subgraph S1["Stage 1 · Candidate Generation"]
        direction TB
        G1["SciBART 파인튜닝<br/>(KP20k 샘플)"]
        G2["Beam Search<br/>후보 KP 생성 · 중복 제거"]
        G3["Present / Absent 분리"]
        G1 --> G2 --> G3
    end

    subgraph S2["Stage 2 · Reranking"]
        direction TB
        R1["후보 전처리<br/>노이즈 · 길이 필터 · 중복 제거"]
        R2["임베딩<br/>SciBERT / MPNet / MiniLM"]
        R3["MMR 재순위<br/>+ Score Fusion"]
        R1 --> R2 --> R3
    end

    OUT["🔑 Top-K 키프레이즈"]
    EV["📏 평가<br/>F1@5 · F1@M · ILD · SR"]

    IN --> PRE --> S1 --> S2 --> OUT --> EV
```

**MMR**

```
MMR_i = λ × sim(doc, c_i) − (1−λ) × max_{s∈S} sim(s, c_i)
```

**Score Fusion**

```
beam_score(i)   = 1 − position_i / (N − 1)
fusion_score(i) = α × beam_score(i) + (1−α) × cosine_sim(doc, c_i)
```

---

## 📚 데이터 & 전처리

### EDA 요약 (KP20k)

| 항목 | 값 |
|---|---|
| 초록 길이 | 평균 148단어 · 중앙값 143단어 · 이상치 기준 316단어 |
| 문서당 KP 수 | 평균 5.3개 · 중앙값 5개 |
| KP 텍스트 길이 | 평균 16.4자 · 이상치 기준 37자 |
| PRMU 비율 | P 60.8% · R 9.7% · M 15.9% · U 13.7% |

> 약 **39.2%의 KP가 본문에 없거나 부분적으로만 존재** → 추출만으로는 한계가 있어 **생성 모델**을 채택했습니다.

<img src="https://raw.githubusercontent.com/js-lee05/keyphrase-extraction/docs/eda/assets/prmu_ratio.png" width="480" alt="PRMU 비율">

### 전처리 단계

1. 초록 없는 문서 제거
2. 긴 문서 제거 (IQR 기준)
3. 중복 문서 제거
4. KP가 많은 문서 제거 (95th percentile)
5. 단어 수가 긴 KP 제거 (95th percentile)
6. 글자 수가 긴 KP 제거 (IQR 기준)
7. 텍스트 정규화 (수식 → `<formula>`, 숫자 → `<digit>`, 공백 정리)

출력 컬럼: `id, title, abstract, keyphrases, prmu, present_kps, absent_kps, source_text, target_text` (Arrow 포맷)

---

## 📈 실험 결과

SciBART가 생성한 **테스트 189건**의 후보(평균 9.2개)를 대상으로 재순위 실험을 진행했습니다.

### 최종 비교 (MPNet 인코더)

| 방법 | F1@5 | F1@M | ILD | SR | F1@5 (Present) | F1@5 (Absent) |
|---|---|---|---|---|---|---|
| Baseline (SciBART 생성 순서) | 0.2670 | 0.2719 | 0.7257 | 0.7513 | 0.3096 | 0.0355 |
| KeyBERT + MMR (λ=0.6) | 0.2468 | 0.2380 | 0.7065 | 0.7143 | 0.2865 | 0.0292 |
| **Score Fusion (α=0.4, λ=0.6)** | **0.2677** | **0.2720** | 0.7083 | 0.7460 | 0.3088 | **0.0361** |

### 실험별 요약

| 실험 | 비교 | 결과 |
|---|---|---|
| Exp 1 | 후보 전처리 적용 vs 미적용 | F1@5 차이 0.003 미만 — 영향 미미 |
| Exp 2 | 인코더: SciBERT vs MPNet vs MiniLM | MPNet+MMR 최고 (F1@5 0.2468), SciBERT는 ILD 0.25로 임베딩 분별력 낮음 |
| Exp 3 | λ sweep 0.0 ~ 1.0 (SciBERT) | λ=0.6 최고지만 F1@5 변화폭 0.017로 평탄 |
| Exp 4 | 정성 분석 | 후보에 없는 정답은 재순위로 복구 불가, stem 기준 exact match의 한계 확인 |
| Exp 5 | Score Fusion α·λ sweep (MPNet) | α=0.4, λ=0.6에서 **처음으로 Baseline 초과** |

<img src="https://raw.githubusercontent.com/js-lee05/keyphrase-extraction/ranker/results/exp5_score_fusion/exp5_score_fusion.png" width="640" alt="Score Fusion sweep">

### 결론

- SciBART의 생성 순서 자체가 강한 신뢰도 신호여서, 코사인 유사도만으로 재순위하면 오히려 성능이 떨어짐
- 생성 순서와 유사도를 결합(Score Fusion)했을 때만 Baseline을 넘어섬
- MMR은 모든 인코더에서 순수 relevance(λ=1.0)보다 일관되게 우수
- Absent KP는 유사도 기반 재순위로는 근본 해결이 어려움 (F1@5 ≈ 0.03)

> 상세 분석: [`ranker` 브랜치 results/analysis.md](https://github.com/js-lee05/keyphrase-extraction/blob/ranker/results/analysis.md)

---

## 🖥️ 시연 데모

FastAPI 추론 서버(`/predict`, `/health`)와 Streamlit UI로 구성된 데모입니다.
제목·초록을 입력하거나 예시 데이터를 불러와 키프레이즈를 추출하고,
**LLM 후처리 사용** 옵션을 켜면 모델 원출력(Raw)과 LLM 후처리 결과(Refined)를 나란히 비교할 수 있습니다.

<div align="center">

[![시연 영상](assets/demo_thumbnail.jpg)](assets/demo.mp4)

▶ **[시연 영상 보기](assets/demo.mp4)** (약 3분 20초)

</div>

---

## 📦 브랜치 구성

| 브랜치 | 역할 |
|---|---|
| [`docs/eda`](https://github.com/js-lee05/keyphrase-extraction/tree/docs/eda) | KP20k EDA 리포트 · 시각화 |
| [`preprocessing`](https://github.com/js-lee05/keyphrase-extraction/tree/preprocessing) / [`dev`](https://github.com/js-lee05/keyphrase-extraction/tree/dev) | KP20k · Inspec 전처리 모듈 |
| [`modeling`](https://github.com/js-lee05/keyphrase-extraction/tree/modeling) | SciBART 파인튜닝 · 후보 생성 · 평가 |
| [`ranker`](https://github.com/js-lee05/keyphrase-extraction/tree/ranker) | KeyBERT + MMR 재순위 · Score Fusion · 실험 결과 |
| [`docs/readme`](https://github.com/js-lee05/keyphrase-extraction/tree/docs/readme) | 연구 계획 · 관련 연구 정리 |
| [`daily-scrum`](https://github.com/js-lee05/keyphrase-extraction/tree/daily-scrum) | 데일리 스탠드업 · 회의록 |

---

## 👤 내 기여 — 모델링 (SciBART 후보 생성)

모델링 파트에서 **Stage 1 후보 생성 파이프라인**(SciBART 파인튜닝 → 생성 → 평가)을 맡았습니다.
생성 결과(`results/predictions.json`)는 그대로 `ranker` 브랜치의 재순위 실험 입력 데이터로 사용되었습니다.

### 1. SciBART 베이스라인 구축 및 구조화

- SciBART 학습·생성 소스코드 베이스라인 작성 (`run_finetuning.py`, `run_candidate_generation.py`)
- 기능별 패키지로 정리: `src/training`, `src/generation`, `src/evaluation`
- 팀 전처리 결과(Arrow 포맷)를 직접 입력받도록 구조 변경하고, 기존 자체 전처리 코드는 제거해 중복 처리 정리

### 2. 학습 데이터셋 빌더 & 파인튜닝 (`src/training`)

- 필수 컬럼 검증, `target_text` 정규화(list → `" ; "` 구분 문자열), 빈 값 샘플 검출
- `Seq2SeqTrainer` 기반 파인튜닝: epoch 단위 평가·저장, `eval_loss` 기준 best 모델 로드, Early Stopping
- KP20k 샘플 데이터셋 구성: train 5,000 / validation 192 / test 189

### 3. 후보 생성기 (`src/generation/candidate_generator.py`)

- Beam Search(`num_beams=20`, `num_return_sequences=10`)로 여러 시퀀스를 생성해 후보 풀 확보
- 생성 문자열 파싱: `;` 구분 형식과 리스트 문자열 형식 모두 처리, 대소문자 무시 중복 제거
- Porter Stemmer 기반으로 원문 포함 여부를 판단해 **Present / Absent 분리**
- 정답 KP도 같은 형식으로 정규화해 예측·정답을 함께 JSON / CSV로 저장

### 4. 평가 모듈 (`src/evaluation/kp_metrics.py`, `run_evaluation.py`)

- Stemming 후 집합 비교로 문서별 Precision / Recall / F1 계산 → Macro 평균
- Overall · Present · Absent를 분리해 평가

### 5. 생성 결과 (테스트 189건)

| 결과 | 평균 후보 수 | 구분 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| `results/` | 9.2 | Overall | 0.2040 | 0.3965 | 0.2617 |
| | | Present | 0.2529 | 0.5800 | 0.3352 |
| | | Absent | 0.0885 | 0.0887 | 0.0826 |
| `results1/` (후보 수 확장) | 16.6 | Overall | 0.1415 | 0.4638 | 0.2109 |
| | | Present | 0.1977 | 0.6588 | 0.2908 |
| | | Absent | 0.0447 | 0.0977 | 0.0535 |

> 후보 수를 늘리면 Recall은 오르지만 Precision이 떨어지는 트레이드오프를 확인했고,
> 이것이 Stage 2 재순위가 필요한 근거가 되었습니다. (수치는 저장된 예측 파일에 `run_evaluation.py` 평가 로직을 적용한 값)

### 6. 협업 운영

- GitHub 레포 파일 구조 정의
- 데일리 스탠드업 로그 · 회의록(MOM) 작성 및 관리

### 실행 방법 (`modeling` 브랜치)

> **Python 3.10 필요** — SciBART 지원 transformers(4.30.0.dev0)가 `tokenizers<0.14`를 요구하며, 이 버전은 Python 3.12 이상용 휠이 없어 설치가 실패합니다.
> 아래 버전 조합으로 설치 → 평가 → 소규모 파인튜닝·후보 생성까지 동작을 확인했습니다 (macOS, Apple Silicon).

```bash
git clone -b modeling https://github.com/js-lee05/keyphrase-extraction.git
cd keyphrase-extraction

python3.10 -m venv .venv
source .venv/bin/activate

# 의존성 (버전 고정)
pip install torch==2.2.2 numpy==1.26.4 datasets==4.0.0 pyarrow==15.0.0 \
            accelerate==0.30.1 sentencepiece==0.2.0 nltk==3.8.1 pandas==2.2.2 tqdm==4.66.4

# SciBART 지원 transformers 설치
git clone https://github.com/xiaowu0162/transformers.git -b scibart-integration
cd transformers && pip install -e . && cd ..

python run_finetuning.py            # 파인튜닝 → outputs/scibart/
python run_candidate_generation.py  # 후보 생성 → results/predictions.json, .csv
python run_evaluation.py            # Overall / Present / Absent P·R·F1
```

- `datasets`는 4.0 이상이어야 합니다. 저장된 Arrow 데이터의 메타데이터가 `List` 타입(4.x 형식)이라 2.x에서는 로드되지 않고, 5.x는 `huggingface-hub>=1.0`을 요구해 SciBART transformers와 충돌합니다.
- `run_evaluation.py`는 저장된 `results/predictions.json`만 읽으므로 학습 없이 바로 실행됩니다.
- `run_candidate_generation.py`는 `run_finetuning.py`가 만든 `outputs/scibart/` 모델이 있어야 실행됩니다.
