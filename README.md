# LLM 파인튜닝 환경 설정 가이드

## 환경 정보

- Python 3.11 (Windows Store)
- 가상환경 경로: `C:\workspace\LLM`
- 용도: Qwen3 한국어 파인튜닝

---

## 1. 가상환경 생성

```powershell
"C:\Users\user\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\python.exe" -m venv C:\workspace\LLM
```

---

## 2. 가상환경 활성화

### PowerShell (최초 1회 실행 정책 설정)
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 활성화
```powershell
# PowerShell
C:\workspace\LLM\Scripts\activate.ps1

# CMD (더 안정적)
C:\workspace\LLM\Scripts\activate.bat
```

활성화 확인:
```
(LLM) PS C:\Users\user>   ← 앞에 (LLM) 표시
```

### 비활성화
```powershell
deactivate
```

---

## 3. 패키지 설치

활성화 상태에서 실행 (어느 폴더에서든 가능):

```bash
pip install unsloth datasets transformers trl
```

설치 위치: `C:\workspace\LLM\Lib\site-packages\`

---

## 4. 파인튜닝 흐름

```
데이터 준비 (data.json)
    ↓
train.py 실행
    ↓
output/ 에 체크포인트 저장
    ↓
GGUF 변환
    ↓
Ollama 등록
    ↓
OpenCode 연결
```

---

## 5. 학습 데이터 형식

`data.json`:
```json
[
  {
    "instruction": "파이썬으로 파일 읽는 코드 짜줘",
    "output": "네, 파일을 읽는 코드입니다:\n```python\nwith open('file.txt', 'r') as f:\n    content = f.read()\n```"
  }
]
```

최소 100개 권장. 구성:
- 한국어 개발 Q&A 40%
- 한국어 일상 대화 30%
- 영어 tool use 예제 30% ← OpenCode 호환 유지용

---

## 6. 파인튜닝 코드

`train.py`:
```python
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import json

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-8B-unsloth-bnb-4bit",
    max_seq_length=4096,
    load_in_4bit=True,  # 3060 12GB 메모리 절약
)

model = FastLanguageModel.get_peft_model(
    model,
    r=8,                # 낮을수록 기존 능력 보존
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
)

with open("data.json") as f:
    raw = json.load(f)

def format(item):
    return {"text": f"### 질문\n{item['instruction']}\n\n### 답변\n{item['output']}"}

dataset = Dataset.from_list([format(x) for x in raw])

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=4096,
    args=TrainingArguments(
        output_dir="./output",
        num_train_epochs=1,       # 적게 시작, 결과 보고 늘리기
        per_device_train_batch_size=2,
        learning_rate=5e-5,       # 낮게 유지 → 기존 능력 보존
        fp16=True,
        save_steps=100,
        logging_steps=10,
    ),
)
trainer.train()

# GGUF 변환 (Ollama 등록용)
model.save_pretrained_gguf("qwen3-korean", tokenizer, quantization_method="q4_k_m")
```

---

## 7. Ollama 등록

`Modelfile`:
```
FROM ./qwen3-korean-Q4_K_M.gguf
SYSTEM "당신은 친절한 한국어 개발 도우미입니다."
```

```bash
ollama create qwen3-korean -f Modelfile
ollama run qwen3-korean
```

---

## 8. OpenCode 연결

`~/.config/opencode/opencode.json`:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "ollama": {
      "baseURL": "http://localhost:11434/v1",
      "models": {
        "qwen3-korean": {
          "name": "qwen3-korean"
        }
      }
    }
  },
  "model": "ollama/qwen3-korean"
}
```

---

## 주의사항

- **Catastrophic Forgetting 방지**: 영어 tool use 데이터 반드시 포함
- **Learning Rate**: 너무 높으면 기존 능력 소실 → `5e-5` 권장
- **Epoch**: 1회씩 돌리고 결과 확인 후 추가 학습
- **데이터가 진짜 자산**: 모델은 바꿔도 데이터는 재활용 가능
