# Attention 메커니즘(트랜스포머의 핵심)의 수학적 원리에 대한 정리

1단계 : 토큰화 = 문장을 토큰으로 나눈다.

![이미지 1](images/step-image-1.png)

2단계 : 토큰 임베딩 : 각 토큰은 숫자벡터(임베딩)으로 변환된다.

![이미지 2](images/step-image-2.png)

3단계 : Q, K, V가 왜 필요한가?

각 단어에 대해서 이제 위와 같은 임베딩이 만들어진다. 우리의 목표는 각 임베딩이 다른 단어로부터 정보를 수집하도록 하여 더 나은 임베딩을 만드는 것이다.

“당신”이라는 단어를 더 잘 이해할려면 어떠한 정보가 더 필요할까?

![이미지 3](images/step-image-3.png)

Q와 K는 매칭되는 대상을 찾고, V는 콘텐츠를 제공한다.

4단계 : Q, K, V 계산

각 임베딩은 학습된 가중치 행렬을 사용하여 Q,K,V 벡터로 변환된다.

![이미지 4](images/step-image-4.png)

![이미지 5](images/step-image-5.png)

5단계 : 행렬곱셈이라는 동일한 연산을 적용, 다른것은 가중치행렬

Backpropagation을 통해 Q와 K가 match가 잘되도록, V가 유용한 콘텐츠를 제공하도록

6단계 : Computing Attention Scores

각 단어에 대해 현재의 단어 Q가 다른 단어의 K와 얼마나 유사한지 계산을 한다.

유사도는 내적을 통해 측정한다. Q와 K가 같은 방향을 가리키면 높은 attention을 의미한다.

![이미지 6](images/step-image-6.png)

(학습 중 기울기를 안정적으로 유지하기 위해 √d로 나눕니다.)

7단계 : Softmax Normalization

합이 100이 되는 확률 분포로 변환한다.

This answers: "How should I distribute my attention across all words?"

8단계 : Full Attention Matrix

Step 9: Computing the Output (Weighted Sum of V)

어텐션 가중치를 사용하여 출력을 계산한다.

![이미지 7](images/step-image-7.png)

이렇게하면 새로운 맥락화된 임베딩이 생성된다.

10단계 : The Complete Attention Flow

![이미지 8](images/step-image-8.png)

11단계 : From attention to LLM

어텐션은 임베딩 E를 E'(맥락화된)로 변환합니다.

<Attention(Q, K, V) = softmax(QK T / √d) × V>
