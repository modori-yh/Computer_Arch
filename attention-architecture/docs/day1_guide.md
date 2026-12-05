# ARCH Lab Attention 과제: Day-1 가이드

> 목표: 오늘은 RTL을 한 줄도 쓰지 않는다. 대신 (1) 과제가 정확히 뭘 요구하는지, (2) 손으로 attention을 한 번 끝까지 계산하고, (3) RTL이 "정답"으로 삼을 bit-accurate Python golden model을 돌려보고, (4) 첫 버전 설계 방향을 정한다.

표기: **[원문]** = 과제 페이지(archlabs.us/apply/task26ai) 인용, **[해석]** = 내 해석/추천.

---

## 1. 과제가 실제로 요구하는 것

### 1.1 계산 (원문 그대로)
- Q = X·W_Q, K = X·W_K, V = X·W_V
- S = Q·Kᵀ
- S를 1/√d_k 로 scale
- **[원문]** "Apply softmax (approximation allowed)"
- O = softmax(S)·V

### 1.2 입출력
- **[원문]** X, W_Q, W_K, W_V 를 텍스트 파일에서 읽어야 함 (`$readmemh`, `$readmemb`, `$fopen`/`$fscanf` 등).
- **[원문]** "You may choose any format, but it must be clearly documented." 예시는 한 줄에 한 row, 공백 구분 (`1 2 3 4` / `5 6 7 8`).
- **[원문]** "Your simulation must write the final output values to an output file."
- **[원문]** VCD waveform dump 생성. Python 등의 검증 스크립트는 optional.
- **[원문]** 시뮬레이터는 Icarus Verilog 또는 Verilator 같은 open-source. Testbench가 파일에서 데이터 로드 → 설계 실행 → 올바른 출력 생성.
- **[원문]** Verilog/SystemVerilog. Chisel 같은 generator도 OK (최종 결과가 open-source 툴로 시뮬레이션되면).

### 1.3 Public repo 필수 내용 (원문)
1. Source code 2. Testbench 3. Input files 4. README.md

### 1.4 정당화해야 할 design decision (원문 목록)
Sequential vs parallel, pipelined vs non-pipelined, fixed-point vs floating-point, bit-width, softmax 구현 방법.
페이지의 block diagram(Data Fetch → Matrix Multiply → Q/K/V buffer → Score → Scale → Normalize → Output MAC → Output Buffer, + Control FSM)은 **[원문]** "provided for reference only".

### 1.5 인터뷰에서 보는 것 (원문)
아키텍처 walkthrough, design decision 설명, precision/latency/complexity trade-off, softmax 구현 설명, 시뮬레이션 데모.
**[원문]** "It is not designed to have a single "correct" solution." → clarity of thought, engineering judgment가 핵심.

### 1.6 페이지에 **없는** 것 [해석]
- 행렬 크기(seq_len, d_model, d_k), bit-width, 마감일, 제출 방법, 채점 기준표 모두 **명시 안 됨**. 즉 크기는 우리가 정하고 README에 적으면 됨.
- 따라서 "작게 시작 → 파라미터화(parameter) → sweep"이 가장 설득력 있는 스토리라고 본다.
- 인터뷰가 평가의 중심이므로, 결과물보다 "왜 이렇게 했고, 다른 선택지는 뭐였고, 숫자로 보면 어떤가"를 말할 수 있어야 함.

---

## 2. 손계산 예제 (seq_len=2, d_model=3, d_k=2)

**먼저 종이에 직접 풀고**, 그 다음 아래 답과 비교하세요.

```
X  = [1 0 1]     Wq = [1 0]    Wk = [1 1]    Wv = [1 0]
     [0 1 1]          [0 1]         [0 1]         [0 2]
                      [1 1]         [1 0]         [0 1]
```

<details><summary>답 보기</summary>

| 단계 | 결과 | 메모 |
|---|---|---|
| Q = X·Wq | [[2,1],[1,2]] | row i = token i의 query |
| K = X·Wk | [[2,1],[1,1]] | |
| V = X·Wv | [[1,1],[0,3]] | |
| S = Q·Kᵀ | [[5,3],[4,3]] | S[i][j] = q_i · k_j (token i가 token j를 얼마나 보나) |
| S/√2 | [[3.5355, 2.1213],[2.8284, 2.1213]] | d_k가 크면 dot product 분산이 커져서 softmax가 한쪽으로 쏠림 → √d_k로 나눔 |
| softmax (row별) | [[0.8044, 0.1956],[0.6698, 0.3302]] | row1: e^0 : e^-1.4142 = 1 : 0.2431 |
| O = P·V | [[0.8044, 1.3911],[0.6698, 1.6605]] | O row1 = 0.8044·[1,1] + 0.1956·[0,3] |

softmax 계산 팁: row에서 **max를 먼저 빼면** (x − max ≤ 0) e^x 가 항상 (0,1] 범위라서 overflow가 없음. 이게 하드웨어에서도 그대로 핵심 트릭이 됨.
</details>

**스스로 생각해볼 질문**
1. S의 크기는 왜 seq_len×seq_len 인가? seq_len이 2배가 되면 연산량은 몇 배?
2. Q, K, V 각각 계산에 곱셈이 몇 번 필요한가? (답: seq·d_model·d_k 씩) S와 O는?
3. softmax는 row 단위인데, row 하나를 계산하려면 S의 어떤 값들이 먼저 준비돼야 하나? → 이게 pipeline 설계의 제약.

---

## 3. Python reference model

파일: `model/ref_model.py` (numpy만 필요)

### 3.1 실행 (WSL2 Ubuntu)
```bash
sudo apt update && sudo apt install -y python3-numpy git iverilog gtkwave
cd ~/Computer_Arch/attention-architecture
python3 model/ref_model.py                       # 손계산 예제, Q8.8
python3 model/ref_model.py --example random --seq 4 --dmodel 4 --dk 4 --seed 1
python3 model/ref_model.py --bits 12 --frac 6 --pfrac 6   # bit-width 바꿔보기
python3 model/ref_model.py --lut-bits 2                   # softmax LUT 줄여보기
```

### 3.2 모델이 하는 일
- **float mode**: numpy float64. "진짜 정답".
- **fixed mode**: RTL이 할 연산을 정수로 그대로 흉내낸 bit-accurate 모델. RTL 출력은 float가 아니라 **이 fixed 결과와 bit 단위로 일치**해야 함.
  - 데이터: signed Q(I.F), 기본 Q8.8 (16-bit). 정수값 = 실수 × 2^F.
  - 곱셈 누적(MAC): accumulator는 2F 소수 bit → round-half-up 후 >>F, saturation. Saturation 횟수를 출력해서 overflow가 숨지 않게 함.
  - 1/√d_k: 상수 곱셈 (Q.8에서 1/√2 → 181). d_k가 4, 16, 64 처럼 4의 거듭제곱이면 그냥 shift.
  - softmax: max 빼기 → e^x = 2^(x·log₂e) → 정수부는 **right shift**, 소수부는 **2^L-entry LUT** → row 합으로 나눗셈.
- 출력 파일 (`data/<example>/`):
  - `X.txt` 등: 사람이 읽는 decimal (row당 한 줄)
  - `X.hex` 등: two's complement hex, row당 한 줄 → `$readmemh`로 바로 읽힘 (공백/줄바꿈은 무시되고 row-major로 채워짐)
  - `golden_Q/K/V/S/Sscaled/P/O.hex`: **중간 결과까지** 저장 → RTL 디버깅할 때 어느 단계에서 틀렸는지 바로 찾을 수 있음
  - `params.vh`: RTL/TB에서 `include`할 크기·bit-width 매크로

### 3.3 실행 결과 읽기 (손계산 예제, Q8.8, LUT 16 entries)
```
P float = [[0.8044 0.1956] [0.6698 0.3302]]
P fixed = [[0.8008 0.1992] [0.6680 0.3320]]
fixed vs float: max|dP| = 0.00365, max|dO| = 0.00730, saturations = 0
```
row1의 exp 분자가 0.2431이 아니라 0.25가 됨. 원인: 2^(-f) LUT index를 **truncation**으로 뽑아서. → 이건 나중에 "softmax 근사 오차" 실험거리.

Random 4×4 예제 bit-width sweep (seed=1, F = bits/2):

| bits | max\|dP\| | max\|dO\| |
|---|---|---|
| 8 (Q4.4) | 0.0340 | 0.0644 |
| 10 (Q5.5) | 0.0139 | 0.0387 |
| 12 (Q6.6) | 0.0098 | 0.0195 |
| 16 (Q8.8) | 0.0081 | 0.0121 |

12→16 bit에서 개선 폭이 작아짐 → 이 구간에서는 data bit보다 softmax LUT 해상도가 오차를 지배할 가능성. (가설. `--lut-bits`를 바꿔서 직접 확인해보세요.)

### 3.4 오늘 해볼 것 (코드 읽기 + 수정)
1. `attention_fixed()`를 위에서부터 읽고 손계산 예제의 integer 값(Q=[[512,256],...], S scaled=[[905,543],...])을 직접 따라가 보기.
2. `--lut-bits` 2/4/6/8 로 max|dP| 변화를 표로 만들기.
3. (도전) LUT index를 truncation 대신 rounding으로 바꾸면 오차가 어떻게 되나? 하드웨어 비용은?
4. (도전) seq_len을 키울 때 saturation이 처음 생기는 bit-width 찾기.

---

## 4. Repo 구조 제안 (`modori-yh/Computer_Arch/attention-architecture/`)

```
attention-architecture/
├── README.md              # 과제 설명(ARCH Lab 과제 링크), 파일 포맷, 실행법, 결과, design decision 요약
├── model/
│   ├── ref_model.py       # float + fixed golden model (오늘 완성)
│   └── compare.py         # (나중에) RTL 출력 vs golden 비교
├── rtl/                   # (Day 2~) Verilog
│   ├── mac.v              # 1개 MAC unit
│   ├── matmul_seq.v       # MAC 1개 재사용하는 sequential matmul
│   ├── softmax_fx.v       # max → exp LUT/shift → sum → divide
│   └── attention_top.v    # control FSM + buffers
├── tb/
│   ├── tb_attention.v     # $readmemh로 입력 로드, $fwrite로 출력, $dumpvars로 VCD
│   └── Makefile           # make sim → iverilog 컴파일/실행
├── data/
│   ├── hand/              # 2x3 손계산 예제 입력 + golden
│   └── random/            # 4x4 random 예제
├── waves/                 # 시뮬레이션이 만든 .vcd (GTKWave로 열기)
└── docs/
    ├── day1_guide.md      # 이 문서
    ├── block_diagram.png
    └── tradeoffs.md       # sweep 결과, 분석
```

### git 처음 쓰는 경우 (WSL2)
```bash
git config --global user.name "YH"
git config --global user.email "<GitHub 이메일>"
cd ~ && git clone https://github.com/modori-yh/Computer_Arch.git
cd Computer_Arch
# attention-architecture/ 폴더를 여기에 복사한 뒤
git add attention-architecture
git commit -m "attention-architecture: add Python reference model and test vectors"
git push      # 비밀번호 대신 GitHub Personal Access Token 또는 `gh auth login` 사용
```
팁: WSL 안(`~/`)에서 작업하세요. `/mnt/c/...` (Windows 쪽)은 느리고 줄바꿈(CRLF) 문제가 생길 수 있음. VS Code는 WSL 터미널에서 `code .`로 열기.

---

## 5. Design decisions: 첫 버전 추천

| 항목 | 선택지 | **v1 추천** | 이유 |
|---|---|---|---|
| Sequential vs parallel | MAC 1개 재사용 / dot-product 단위 병렬 / systolic array | **MAC 1개 sequential** | 정확성 먼저. FSM과 주소 생성만 맞으면 됨. golden 중간값과 단계별 비교 쉬움. 이후 MAC 개수 = parallelism parameter로 sweep |
| Pipelining | 없음 / MAC 내부 pipeline / stage 간 pipeline | **없음 (1-cycle MAC, stage 순차 실행)** | 첫 RTL에서 hazard·valid 신호 관리까지 하면 디버깅 지옥. v2에서 MAC에 register 넣고 latency/Fmax 비교 |
| Fixed vs floating | IEEE FP / bfloat16 / fixed | **Fixed Q8.8** | FP adder/multiplier는 구현 비용 큼. Python fixed model과 bit-exact 비교 가능. FPGA 경험(DSP slice)과도 연결 |
| Bit-width | 8/12/16/… | **16-bit data, 34+ bit accumulator, 8-bit prob 소수부** | 위 sweep에서 오차 ~1e-2, saturation 0. accumulator는 넉넉히 → overflow 걱정 제거. 이후 8/12bit로 줄이며 trade-off 측정 |
| Softmax | 정확한 exp+div / Taylor / piecewise linear / base-2 LUT+shift | **max-subtraction + base-2 (shift + 16-entry LUT) + sequential divider** | 곱셈 1번(×log₂e) + shift + 작은 LUT. 오차가 작고 설명하기 쉬움. 나눗셈은 row당 seq_len번이라 느린 divider로 충분 |
| Resource sharing | Q/K/V/S/O 각자 matmul unit / 하나 공유 | **MAC 1개를 모든 matmul이 공유** | 면적 최소, FSM이 phase(Q→K→V→S→softmax→O)만 바꿔주면 됨. 대신 latency 큼 → 인터뷰 trade-off 포인트 |

**한 줄 요약 [해석]**: v1 = "느리지만 확실히 맞는" 설계. 그 다음 v2/v3에서 parallelism, pipeline, bit-width, softmax 방식을 하나씩 바꿔가며 cycle 수 / 오차 / (가능하면 Yosys로) 면적을 표로 비교 → 이게 인터뷰에서 가장 강한 스토리.

v1 예상 cycle 수 (손계산 예제): Q,K,V = 3·(2·3·2)=36, S = 2·2·2=8, O = 2·2·2=8 MAC cycle + softmax. 직접 random 4×4에서도 계산해보세요.

---

## 6. Day-1 체크리스트
- [ ] 과제 페이지 원문 직접 한 번 읽기
- [ ] 손계산 예제 종이에 풀기 → 답 비교
- [ ] WSL에 numpy, iverilog, gtkwave 설치
- [ ] `ref_model.py` 실행, 출력의 integer 값 손으로 따라가기
- [ ] `--lut-bits`, `--bits` sweep 표 만들기
- [ ] repo에 `attention-architecture/` 올리고 첫 commit

## 다음 (Day 2 예고)
`rtl/mac.v` 하나 + 작은 testbench로 iverilog 첫 시뮬레이션, VCD를 GTKWave로 열기. 그 다음 sequential matmul로 `golden_Q.hex`와 bit-exact 일치시키기.
