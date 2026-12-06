# attention-architecture

ARCH Lab의 박사과정 지원자 과제(Hardware Implementation of Attention Mechanism)를 푸는 프로젝트입니다.
과제 원문: <https://archlabs.us/apply/task26ai/> (게시일 2026-04-06)

## 과제 소개
- 박사과정 지원자가 **현대 머신러닝의 수학적 개념을 효율적인 하드웨어 구현으로 전환하는 능력**을 평가하기 위한 과제.
- 정답이 하나인 과제가 아니다. 여러 설계 방식을 탐색하고, trade-off를 비교하고, 내린 결정을 정당화하는 것을 본다.
- 평가에서 강조하는 것: 사고의 명확성, 엔지니어링 판단력, 수학 개념과 실제 하드웨어 구현을 연결하는 능력.

## 과제 목표
Verilog 또는 SystemVerilog 같은 HDL로 **단순화된 scaled dot-product attention**을 구현하고, 오픈소스 도구로 시뮬레이션한 뒤, 면접에서 결과를 발표한다.
최종 설계가 표준 오픈소스 도구로 시뮬레이션된다면 Chisel 같은 상위 HDL 프레임워크로 Verilog/SV를 생성해도 된다.

Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V

## 입력
- 토큰/입력 벡터 X
- 학습된 가중치 행렬 W_Q, W_K, W_V

## 핵심 연산
1. Q = X·W_Q, K = X·W_K, V = X·W_V
2. S = Q·Kᵀ
3. S = S / √d_k
4. softmax 적용 (근사 허용)
5. O = softmax(S)·V

## 요구 사항
- **입력 처리**: 모든 입력은 텍스트 파일에서 읽는다. (`$readmemh`, `$readmemb`, `$fopen`/`$fscanf` 등) 파일 형식은 자유지만 명확히 문서화해야 한다.
- **출력**: 최종 출력값을 파일에 기록하고, 디버깅/검증용 VCD 파형 파일을 생성한다. Python 등의 테스트 스크립트는 선택.
- **시뮬레이션**: Icarus Verilog(iverilog) 또는 Verilator. 테스트벤치가 파일에서 데이터를 읽고, 설계를 실행하고, 올바른 출력을 만들어야 한다.
- **공개 저장소**: 소스 코드, 테스트벤치, 입력 파일, README.md.

## 설계에서 스스로 결정하고 정당화할 것
- 순차(sequential) vs 병렬(parallel) 구조
- 파이프라인 vs 비파이프라인
- 고정소수점 vs 부동소수점
- 비트 폭
- softmax 구현 방법

원문의 블록 다이어그램(Data Fetch → Matrix Multiply → Q/K/V Buffer → Score → Scaling → Normalization → Output MAC → Output Buffer, Control FSM)은 참고용이며 따를 필요는 없다.

## 사전 이해 (원문 "Preliminaries")
- 부동소수점 구현이 꼭 필요한 건 아니지만, 아래 맥락에서 하드웨어 이해를 보여줘야 한다: 고정소수점 연산, 자원 제약(곱셈기, 메모리, latency), 근사 전략(특히 softmax).
- 구현 전에 작은 예제(예: 토큰 2개)를 손으로 풀고 Q, K, score, softmax, output을 직접 검증해 볼 것을 강하게 권장한다.

## 사전 지식
- [Notes on the math behind attention (English)](docs/prior-knowledge.md): [참고 사이트](https://resources.criodo.com/resources/attention-mechanism-math/)를 보고 직접 정리한 노트

## 면접에서 기대하는 것
- 아키텍처 설명
- 설계 결정 설명
- precision, latency, complexity 측면의 trade-off 논의
- softmax 구현 방식 설명
- 시뮬레이션 환경 시연
