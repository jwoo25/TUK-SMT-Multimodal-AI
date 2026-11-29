# GEMINI.md — TUK-SMT-Multimodal-AI 프로젝트 규칙

본 문서는 `TUK-SMT-Multimodal-AI` 저장소에서 모든 개발자 및 AI 에이전트가 반드시 준수해야 하는 프로젝트 핵심 원칙과 협업 규약을 정의합니다.

---

## 1. 데이터 무결성 및 누수(Data Leakage) 절대 금지

- **데이터셋 분할 원칙**: AI-Hub SMT 전수 데이터 **46,220쌍** 기준
  - 원본 `Training` **41,085쌍** → Stratified 80:20 분할로 **Train 32,868쌍 / Val 8,217쌍** 생성
  - 원본 `Validation` **5,135쌍** → **독립 Test Set으로 완전 봉인** (학습·튜닝·스케일러 적합·임계값 탐색 시 절대 접근 금지)
- **고유 ID 1:1 매핑 및 파싱 무결성**:
  - 고유 ID 기반 이미지–JSON 1:1 매핑을 수행하며 **Zero-padding 불일치 방어** 로직을 반드시 적용한다.
  - 중복 폴더 등으로 인한 **중복 ID 0건** 및 **Train/Val/Test 분할 간 교집합 0건**을 `assert`로 강제 검증한다.
  - JSON 내 `sensor_sequence` 및 메타데이터는 **멀티스레드(`ThreadPoolExecutor`) 단일 파싱** 구조를 유지한다.
- **센서 정규화 누수 차단**:
  - 5대 센서 변수(`temperature`, `humidity`, `vibration`, `acceleration`, `noise`)의 `StandardScaler`는 **반드시 Train 셋 통계로만 `fit`** 하고, Val/Test 셋에는 **`transform`만 적용**한다.
  - 적합된 통계는 `scaler_stats.json`으로 자동 저장하여 추론 및 재현성을 보장한다.

---

## 2. SMT 도메인 특화 데이터 증강 원칙

모든 데이터 증강은 **Train 셋에만 샘플별 온라인 확률적(Online Stochastic) 방식**으로 적용하며, `--use_aug` 플래그로 On/Off를 제어한다. Val/Test 셋에는 증강을 절대 적용하지 않는다.

- **허용 증강 (O)**:
  - **이미지 (Vision)**:
    - 좌우 반전 (`RandomHorizontalFlip`)
    - 상하 반전 (`RandomVerticalFlip`)
    - `0° / 90° / 180° / 270°` 직각 회전 (PCB 부품의 수직/수평 배치 대칭성 보존)
    - 미세 밝기/대비 조절 (`brightness=0.1`, `contrast=0.1`, 즉 ±10% 이내)
  - **센서 (Time-Series)**:
    - 가우시안 노이즈 주입 (`σ = 0.02`)
    - 채널별 진폭 스케일링 (`±5%`, 즉 `0.95 ~ 1.05` 배율)
- **금지 증강 (X — 절대 포함 금지)**:
  - 강한 색상 왜곡 (**Hue / Saturation** 변형 금지)
  - 과도한 랜덤 크롭 (`RandomCrop`, `RandomResizedCrop` 등 PCB 외곽 결함 소실 위험)
  - 시계열 시간축 셔플 (**Time Shuffle** 금지 — 설비 센서 시계열 인과성 훼손)

---

## 3. 실험 재현성 및 통제 변인

- **시드 고정**: 기본 난수 시드는 `seed=42`로 고정한다 (`random`, `numpy`, `torch`, `cuda`).
- **설정 외부화 및 경로 인자화**:
  - 모든 하이퍼파라미터와 경로는 CLI 인자 및 YAML 설정 파일(`configs/default.yaml`)로 외부화한다.
  - Colab/로컬 등 특정 환경의 **절대 경로 하드코딩을 금지**하며, 반드시 `--data_dir`, `--output_dir` 인자로 주입한다.
- **표준 산출물 자동 저장**:
  - 모든 실험 결과는 `outputs/<exp_name>/` 하위에 아래 산출물을 자동 저장한다:
    - `config.yaml` (또는 실행 config)
    - `scaler_stats.json`
    - `history.csv`
    - `best_model.pt`
    - `confusion_matrix.png`
    - `eval_report.json`

---

## 4. 검증 원칙 (Agent 행동 규칙)

- **Dry-run 우선 검증**:
  - 전체 6GB 데이터셋 학습 대신 더미 텐서 또는 소규모 1~2 배치 대상 `--dry_run` 단위 테스트로 텐서 Shape, Loss, Backward, 스케일러 무결성, 메모리 오류를 먼저 검증한다.
- **환각(Hallucination) 절대 금지**:
  - 참고문헌, 실험 수치, 클래스 매핑, Phase 2 RAG 매뉴얼 내용 등을 임의로 추측하거나 창작하지 않는다.
  - 다중 분류(`multiclass`) 클래스 매핑은 실제 데이터 전수 집계 결과(`configs/class_map.json`)를 로드하여 사용한다.

---

## 5. Git 협업 및 표준 디렉토리 구조

- **브랜치 전략**:
  - 초기 세팅 이후 **`main` 브랜치 직접 커밋·푸시 금지**.
  - 기능별 브랜치(`feat/data-pipeline`, `feat/multiclass-gated`, `feat/benchmark-xai`, `feat/rag-dashboard`)에서 작업 후 Pull Request(PR)를 통해 `main`에 병합한다.
- **커밋 메시지 접두사 규약**:
  - `[feat]` 새로운 기능 추가
  - `[fix]` 버그 수정
  - `[refactor]` 코드 구조 개선 및 리팩토링
  - `[exp]` 실험 설정 및 결과 기록
  - `[docs]` 문서 작성 및 수정
- **`.gitignore` 필수 제외 대상**:
  - `data/`, `*.jpg`, `*.jpeg`, `*.png` (단, `outputs/**/*.png` 요약 그래프는 예외 허용)
  - `*.pkl`, `*.parquet`, `*.npy`, `*.pt`, `*.pth`, `*.onnx`
  - `chroma_db/`, `faiss_index/`, `.env`, `__pycache__/`
- **표준 디렉토리 구조**:
  ```text
  TUK-SMT-Multimodal-AI/
  ├── GEMINI.md
  ├── configs/
  ├── src/
  │   ├── data/
  │   ├── models/
  │   ├── benchmark/
  │   ├── xai/
  │   └── rag/
  ├── knowledge_base/
  ├── app/
  ├── tests/
  └── notebooks/
  ```
