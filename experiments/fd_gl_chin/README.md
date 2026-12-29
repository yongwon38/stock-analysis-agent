# FD-GL-CHIN (2026-12-29)

보고서: `docs/research/s0/fd_gl_chin_results.md`. 기획서: `docs/research/s0/fd_gl_chin_research_plan.md`. 규칙: `configs/fd_gl_chin.yaml`(결과를 보기 전에 고정).
시드 0. 가짜 신호 난수 51·52·53. 자료는 2024-12-18까지만 읽는다.

저장소 맨 위 폴더에서 `PYTHONPATH=.`로 실행한다. `experiments/fd_full/artifacts`와 `experiments/gl_chin_diagnosis/artifacts`의 저장된 예측이 필요하다.

```
python -m src.tchin.gl.run_fd_gl --check        # 저장된 예측, 단위, 누수 점검
python -m src.tchin.gl.run_fd_gl --planted 1    # M1~M4 합성 시험
python -m src.tchin.gl.run_fd_gl --real 1       # M1~M4 실제 17구간
python -m src.tchin.gl.run_fd_gl --planted 2    # M5, M6 합성 시험
python -m src.tchin.gl.run_fd_gl --real 2       # M5, M6 실제 17구간 (약 18분)
python -m experiments.fd_gl_chin.analyse --stage 1
python -m experiments.fd_gl_chin.analyse --stage 2
python -m experiments.fd_gl_chin.level          # 결과를 본 뒤 더한 확인
python -m experiments.fd_gl_chin.figures
sha256sum -c experiments/fd_gl_chin/existing_results.sha256    # 이전 결과가 그대로인지
```

`--real`은 같은 규칙으로 합성 시험을 통과해야 실행된다. M5가 중간에 끊기면 `artifacts/pooled_*`를 지우고 다시 실행한다. 예측(`artifacts/`)은 git에 올리지 않는다.
표의 비율은 0.01 = 1%다. 모델 이름 뒤의 `/A`는 직전 250일, `/B`는 과거 여러 해로 벌점을 고른 것이다.

| 파일 | 내용 |
|---|---|
| scores, comparisons, success.json | 지표, 비교와 신뢰구간(`family_`는 다중비교 보정), 성공 기준 |
| stage_1_scores, stage_1_comparisons, stage_1.json | 1차(M1~M4) 중간 결과, M5 보류 여부 |
| by_window, by_stock | 구간별, 종목별 |
| error_by_component, common_and_own, kospi | 성분별 오차, 시장 모델 |
| level_exploratory | 평균 수준과 움직임 (탐색적) |
| penalties, jaccard, group_strengths, lambda_1, lambda_2 | 벌점, 곱의 겹침, M5 보정 분산, 축소 계수 |
| planted_1, planted_2 | 합성 시험 |
| resources, manifest_1, manifest_2, check.json | 시간과 메모리, 설정·코드 해시, 점검 |
