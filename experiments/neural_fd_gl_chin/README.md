# Neural FD-GL-CHIN 실행 안내

저장소 루트의 Python 환경에서 실행한다. [연구 설계](../../docs/research/s0/neural_fd_gl_chin_research_plan.md)와 [설정](../../configs/neural_fd_gl_chin.yaml)을 참고한다.

## 학습 없이 확인하기

```powershell
python -m src.tchin.neural.run_neural_fd_gl --check
python -m pytest tests/unit/tchin/test_neural_fd_gl.py -q
```

인자를 생략하면 도움말만 출력한다. `--check`는 CPU에서 가상 입력으로 10개 신경망을 순전파하고 기존 final_2.npz의 M0·M3 배열 크기를 확인한다. 원본 패널을 불러오거나 가중치를 갱신하지 않는다. 실제 실험에는 FD-GL-CHIN의 로컬 패널과 R0 예측 파일도 필요하다.

## 후속 실험에서만 사용할 명령

아래 첫 세 명령은 각각 학습을 시작한다. 단일 모델과 전체 실험 중 원하는 범위를 선택한다. 합성 실험은 실제 패널을 읽지 않는다.

```powershell
python -m src.tchin.neural.run_neural_fd_gl --synthetic
python -m src.tchin.neural.run_neural_fd_gl --train --model N3-B --horizon 1
python -m src.tchin.neural.run_neural_fd_gl --train --all
```

저장된 17구간의 예측이 모두 있어야 해당 모델을 평가할 수 있다. N0는 기존 저장 예측만 이용한다.

```powershell
python -m src.tchin.neural.run_neural_fd_gl --evaluate --model N3-B --horizon 1
python -m src.tchin.neural.run_neural_fd_gl --evaluate
```

- `--config`로 별도 YAML을 지정할 수 있다. 실제 실험에서 기간 생략 시 1·5·20일을 각각 실행한다.
- 출력은 이 폴더 아래 `artifacts/{real,synthetic}/<해시>/`에 모인다. 해시는 신경망 모듈 코드와 설정을 반영한다. 외부 FD 코드나 원본 자료를 바꾼 경우 기존 체크포인트를 재사용하지 않도록 별도 실험 폴더를 확보한다.
- 같은 명령을 다시 실행하면 완료한 구간을 건너뛰고 신경망은 마지막으로 저장한 epoch부터 이어 간다. N0-B는 미완료 구간을 처음부터 계산한다.
- 구간별 NPZ의 at는 FD 행 번호, forecast는 과거 평균 대비 표준화 예측, raw는 보정 전 출력이다. metadata에 검증 결과나 선택 벌점과 N7 보정 계수를 기록한다.
- 평가표는 `reports/<모델과 기간>/scores.csv`와 `comparisons.csv`에 저장한다. N0 단독 평가는 scores.csv만 생성한다. 합성 결과는 synthetic.csv에 기록한다.
- CUDA 사용 가능 시 자동 선택하며 BF16 미지원 장치는 FP32를 쓴다. 메모리가 부족하면 설정 사본에서 batch_size를 낮춘다. 같은 날짜의 종목은 분할하지 않는다.
