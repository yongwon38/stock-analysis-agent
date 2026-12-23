# T-CHIN v2 원문 변경 기록 (DEVIATIONS)

원문과 다르게 구현하는 유일한 경로. 사용자 승인 일자가 없는 항목은 무효.

- 기준 원문: `docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`, `docs/research/tchin_v2/T-CHIN_v2_논문초안.pdf`
- 요구사항 ID와 원문 인용: `docs/research/tchin_v2/REQUIREMENTS.md`
- "원문" 열에는 REQUIREMENTS.md의 인용을 글자 그대로 옮긴다. 승인 전에는 원문대로 구현한다.

| 요구사항 ID | 원문 | 변경 내용 | 이유 | 사용자 승인 일자 |
|---|---|---|---|---|
| SPEC-§1.1-01 | \| 대상 종목 \| 삼성전자 OHLCV, 일별 로그수익률, 거래량 변화, 실현변동성, 수급 \| 장 마감 시 실제 이용 가능 여부 확인 \| | S0 데이터셋·P0 실험에서 "수급"(외국인·기관·연기금 순매수)을 입력에서 뺀다. 나머지 항목은 원문대로 쓴다. 과거 자료를 확보하면 복원한다. | 자료 확보 불가: pykrx 투자자별 거래대금이 2026-12-19 기준 모든 날짜에 빈 값을 반환하고(KRX 로그인 필요 추정), DB 기존 값도 0칸이다. 무료 과거 원천이 없다(`docs/research/s0/backfill_log.md`). | 2026-12-20 |
| PAPER-§2.1-08 | 자체/동종<br>삼성전자, 하이닉스, NVDA, AMD, TSMC<br>OHLCV, 수익률, 수급; 거래소별 시각·휴장 | S0 데이터셋·P0 실험에서 "수급"을 입력에서 뺀다(SPEC-§1.1-01 항목과 같은 변경). 나머지는 원문대로 쓴다. | SPEC-§1.1-01 항목과 같다. | 2026-12-20 |
| SPEC-§1.1-05 | \| 거시 \| USD/KRW, DXY, VIX, VKOSPI, Fear & Greed, 2·10년 금리 및 스프레드 \| 시각/공표 지연·데이터 vintage \| | S0 데이터셋·P0 실험에서 VKOSPI를 입력에서 뺀다. 나머지는 원문대로 쓰며, 2·10년 금리와 스프레드는 미국 재무부 공식 일별 금리표에서 받는다. 과거 자료를 확보하면 복원한다. | 자료 확보 불가: VKOSPI 과거 시계열의 무료 원천이 없다(yfinance 미제공, KRX 로그인 필요). | 2026-12-20 |
| SPEC-§1.1-07 | \| 펀더멘털/산업 \| 실적, PER/PBR, EPS 전망, DRAM/NAND 가격, 수출 \| 공시일·revision·데이터 라이선스 확인 \| | S0 데이터셋·P0 실험에서 이 그룹 전체(실적, PER/PBR, EPS 전망, DRAM/NAND 가격, 수출)를 입력에서 뺀다. 자료를 확보하면 공시일·revision 규칙과 함께 복원한다. | 자료 확보 불가: 실적·수출은 API 키(DART, 관세청)가 필요하고 DRAM/NAND 가격은 유료다. 사용자가 이번 단계에서는 빼고 진행하기로 결정했다. | 2026-12-20 |
| PAPER-§2.1-11 | 원자재/산업<br>WTI, 금, 구리, DRAM, NAND, 실적<br>선물 롤 및 시점별 공시; 자료 확보 검증 | S0 데이터셋·P0 실험에서 DRAM, NAND, 실적을 입력에서 뺀다(SPEC-§1.1-07 항목과 같은 변경). 원자재는 원문대로 쓴다. | SPEC-§1.1-07 항목과 같다. | 2026-12-20 |
| SPEC-§1.1-05 | \| 거시 \| USD/KRW, DXY, VIX, VKOSPI, Fear & Greed, 2·10년 금리 및 스프레드 \| 시각/공표 지연·데이터 vintage \| | S0 데이터셋·P0 실험에서 Fear & Greed(공포탐욕지수)도 입력에서 뺀다(VKOSPI 항목에 더함). `configs/features.yaml`에서 명시적으로 제외하고 스냅샷 manifest에 남긴다. 과거 자료를 확보하면 복원한다. | 자료 확보 불가: DB의 `sentiment_fear_greed_index`가 P(2024-12-19) 이전 관측 0건이라 s0_v3에서 조용히 빠졌다(spec-fidelity-reviewer 지적). 사용자가 2026-12-23 수집 시도 대신 제외를 선택했다. | 2026-12-23 |
| PAPER-§2.1-10 | 거시 및 심리<br>USD/KRW, DXY, VIX, 금리차, Fear & Greed<br>수준·차분·공개 시각·revision | S0 데이터셋·P0 실험에서 Fear & Greed를 입력에서 뺀다(SPEC-§1.1-05 Fear & Greed 항목과 같은 변경). 나머지는 원문대로 쓴다. | SPEC-§1.1-05 Fear & Greed 항목과 같다. | 2026-12-23 |
| SPEC-§8.2-11 | 최소 3개 seed는 pilot 기준; 확증 CI는 Monte Carlo 안정성 기반 반복수를 결정. | P0 1묶음의 확률적 트리 모형(LGBM, XGB)을 seed 1개(seed 0)로 실행한다. seed 평균 코드는 남겨 두어 설정(`configs/baseline.yaml` seeds)만 [0, 1, 2]로 되돌리면 원문대로 실행된다. 딥러닝 모형의 seed 수는 이 항목에 포함하지 않는다. | 사용자 지시(2026-12-23): 작업 시간 단축을 위해 LGBM·XGB는 seed 하나씩만 쓴다. seed 간 변동은 보고하지 않으므로 트리 모형 결과의 seed 민감도는 알 수 없다. | 2026-12-23 |
| SPEC-§8.2-11 | 최소 3개 seed는 pilot 기준; 확증 CI는 Monte Carlo 안정성 기반 반복수를 결정. | P0 2묶음 딥러닝 기준 모형과 T-CHIN의 학습·성능평가를 seed 1개(seed 0)로 고정해 실행한다. seed 간·fold 간 설명 비교와 seed/구조 재탐색 refit 변동 분리를 요구하는 원문 조항은 이 항목으로 바꾸지 않으며, P7 시작 전에 사용자에게 따로 확인한다. | 사용자 지시(2026-12-23): "시드는 다른 모델들과 동일하게 하나로 고정해서 진행해." seed 간 변동을 보고하지 않으므로 성능 차이가 seed 운인지 구분할 수 없다. | 2026-12-23 |
| SPEC-§8.2-01 | \| P0 \| Random walk, historical mean, Elastic Net, ARIMAX/VAR, GARCH-t, LGBM/XGB lag, DLinear/TCN, PatchTST/iTransformer/TimeXer \| 강한 baseline, 동일 입력·cutoff·기간·horizon \| | P0에서 DLinear와 PatchTST를 보류한다. TCN, iTransformer, TimeXer는 실행한다. 사용자가 따로 지시하면 두 모형을 실행해 복원한다. 그 전에는 원문의 P0 목록을 모두 마쳤다고 쓰지 않는다. | 사용자 지시(2026-12-23): "DLinear와 PatchTST는 일단 빼고 진행해. 그 둘은 나중에 따로 내가 지시하면 볼거니까". 배경은 설계 문서 §8.7. | 2026-12-23 |
| SPEC-§8.1-11 | 거래 시뮬레이션은 체결 가능 시점·수수료·슬리피지·거래량과 turnover·시장 노출·MDD를 포함. | S0의 가상 매매 평가(`src/tchin/evaluation/backtest.py`)에서 세금·수수료·슬리피지를 0으로 두고 순수 매매수익만 계산한다. 체결 시점, 거래 횟수, 시장 노출, MDD는 계산한다. 비용은 `cost_per_side`로 되살릴 수 있다. S1 이후 백테스트와 승격 심사에는 적용하지 않는다. | 사용자 지시(2026-12-23): "세율은 따지지 마. 단순 매매수익만 확인해." 거래가 잦은 모형의 수익은 실제보다 높게 나온다. | 2026-12-23 |
