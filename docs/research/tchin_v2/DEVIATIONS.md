# T-CHIN v2 원문 변경 기록 (DEVIATIONS)

원문과 다르게 구현하는 유일한 경로. 사용자 승인 일자가 없는 항목은 무효.

- 기준 원문: `docs/research/tchin_v2/T-CHIN_v2_개발및실험명세.md`, `docs/research/tchin_v2/T-CHIN_v2_논문초안.pdf`
- 요구사항 ID와 원문 인용: `docs/research/tchin_v2/REQUIREMENTS.md`
- "원문" 열에는 REQUIREMENTS.md의 인용을 글자 그대로 옮긴다. 승인 전에는 원문대로 구현한다.

| 요구사항 ID | 원문 | 변경 내용 | 이유 | 사용자 승인 일자 |
|---|---|---|---|---|
| SPEC-§9-01 | 권장 모듈:<br>` ```text `<br>`src/tchin/`<br>`  data/{calendar,point_in_time,features,dataset}.py`<br>`  model/{temporal_basis,encoder,interactions,regime,heads}.py`<br>`  train/{losses,discovery,walk_forward,racing}.py`<br>`  xai/{ledger,sensitivity,support,reference}.py`<br>`  evaluation/{forecast,calibration,bootstrap,backtest,synthetic}.py`<br>`  serving/{predict,registry,monitoring}.py`<br>`configs/{baseline,pure,lite,panel,hybrid}.yaml`<br>`tests/{test_leakage,test_basis,test_ledger,test_gradients,test_parity}.py` | 패키지 위치를 `src/tchin/` 대신 저장소 최상위 `tchin/`으로, 실험 config 위치를 `configs/` 대신 `experiments/`(실험별 config·결과 manifest)로 바꾼다. 하위 모듈 구성(`data/ model/ train/ xai/ evaluation/ serving/`)과 파일 이름은 원문대로 둔다. | 프로젝트 설계 결정: 이 저장소는 `src/` 없이 최상위 패키지(`tchin/`, `trading/`)를 쓰고 새 실험은 `experiments/`에 둔다(설계 문서 `docs/superpowers/specs/2026-12-19-tchin-trading-guidance-design.md` §6). | (사용자 승인 대기) |
