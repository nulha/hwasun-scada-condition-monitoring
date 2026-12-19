# Korean labels in the result files

Column names and row labels of the files in `work/rev1/det/tables` and `work/rev1/win/det/tables` that are written in Korean, with their meaning.
The labels are keys of the scripts that read these files and were therefore left unchanged.

| Label | Meaning |
|---|---|
| `11개 결함 평균` | mean of the eleven fault settings |
| `12, 24개월` | 12 and 24 months |
| `12·24개월` | 12 and 24 months |
| `12개월` | training history of 12 months |
| `12개월 제출본` | training history of 12 months, threshold rule of the first version |
| `12개월 확장` | training history of 12 months, extended threshold grid |
| `14일` | windows of 14 days |
| `14일 이내` | first alarm within 14 days (share of the injected windows) |
| `1개월` | training history of 1 month |
| `1개월 제출본` | training history of 1 month, threshold rule of the first version |
| `1개월 확장` | training history of 1 month, extended threshold grid |
| `24개월` | training history of 24 months |
| `24개월 제출본` | training history of 24 months, threshold rule of the first version |
| `24개월 확장` | training history of 24 months, extended threshold grid |
| `28일 이내` | first alarm within 28 days (share of the injected windows) |
| `2주` | training history of two weeks |
| `2주 제출본` | training history of two weeks, threshold rule of the first version |
| `2주 확장` | training history of two weeks, extended threshold grid |
| `2주~12개월 평균` | mean of the histories from two weeks to 12 months |
| `2주~3개월` | histories from two weeks to 3 months |
| `2주~6개월` | histories from two weeks to 6 months |
| `2주~6개월 평균` | mean of the histories from two weeks to 6 months |
| `3개월` | training history of 3 months |
| `3개월 제출본` | training history of 3 months, threshold rule of the first version |
| `3개월 확장` | training history of 3 months, extended threshold grid |
| `3일 이내` | first alarm within 3 days (share of the injected windows) |
| `42일` | windows of 42 days |
| `42일 이내` | first alarm within 42 days (share of the injected windows) |
| `4개 모델` | four models (IEC, GBM, NN, PINN) |
| `5 % 출력 저감` | 5% derating |
| `6~24개월` | histories from 6 to 24 months |
| `6개 이력` | six histories (mean) |
| `6개 이력 평균` | mean of the six histories |
| `6개월` | training history of 6 months |
| `6개월 제출본` | training history of 6 months, threshold rule of the first version |
| `6개월 확장` | training history of 6 months, extended threshold grid |
| `7일 이내` | first alarm within 7 days (share of the injected windows) |
| `CUSUM(검증 선택 k) - CUSUM(k=0.5)` | CUSUM with k selected on the validation quarter minus CUSUM with k = 0.5 |
| `CUSUM(검증 선택 k) - EWMA(0.05)` | CUSUM with k selected on the validation quarter minus EWMA with weight 0.05 |
| `EWMA(검증 선택 λ) - EWMA(0.05)` | EWMA with the weight selected on the validation quarter minus EWMA with weight 0.05 |
| `GBM+B 1위 횟수` | number of first places of GBM+B |
| `NN+B, 터빈 간 점수 + EWMA` | NN+B, cross-turbine score and EWMA |
| `PINN+S 1위 횟수(6개 이력)` | number of first places of PINN+S (of six histories) |
| `PINN+S, 단일 터빈 + EWMA` | PINN+S, score of the single turbine and EWMA |
| `PINN+S, 터빈 간 점수 + EWMA (제안)` | PINN+S, cross-turbine score and EWMA (proposed) |
| `PINN+S, 터빈 간 점수, 누적 없음` | PINN+S, cross-turbine score, no accumulation |
| `검증 분기` | threshold of the validation quarter |
| `검증 분기, 그대로(표 3)` | threshold of the validation quarter, as is (Table 5 of the paper; Table 3 of the first version) |
| `검증 분기, 합산 1.0건으로 조정` | threshold of the validation quarter, rescaled to at most 1.0 false alarm episode per 1000 h pooled over folds 5 to 10 |
| `검출률` | detection rate |
| `경보시간 %` | share of hours in alarm (%) |
| `경보시간 % 0.25` | share of hours in alarm (%), target of 0.25 episodes per 1000 h |
| `경보시간 % 0.5` | share of hours in alarm (%), target of 0.5 episodes per 1000 h |
| `경보시간 % 1` | share of hours in alarm (%), target of 1 episodes per 1000 h |
| `경보시간 % 2` | share of hours in alarm (%), target of 2 episodes per 1000 h |
| `경보시간 % 4` | share of hours in alarm (%), target of 4 episodes per 1000 h |
| `로그비 표준편차` | standard deviation of the log ratio |
| `분기별 맞춤` | threshold matched in each test quarter |
| `분기별 맞춤(표 2 정의)` | threshold matched in each test quarter (definition of Table 3 of the paper; Table 2 of the first version) |
| `사전순차` | prequential threshold |
| `사전순차, 그대로(표 3)` | prequential threshold, as is (Table 5 of the paper; Table 3 of the first version) |
| `사전순차, 합산 0.5건` | prequential threshold, rescaled to at most 0.5 episodes per 1000 h pooled over folds 5 to 10 |
| `사전순차, 합산 1.0건으로 조정` | prequential threshold, rescaled to at most 1.0 episode per 1000 h pooled over folds 5 to 10 |
| `사전순차, 합산 2.0건` | prequential threshold, rescaled to at most 2.0 episodes per 1000 h pooled over folds 5 to 10 |
| `사전순차/맞춤 비율(기하평균)` | ratio of the prequential to the matched threshold (geometric mean) |
| `실현 오경보율` | realized false alarm rate (episodes per 1000 h) |
| `실현율 0.25` | realized false alarm rate, target of 0.25 episodes per 1000 h |
| `실현율 0.5` | realized false alarm rate, target of 0.5 episodes per 1000 h |
| `실현율 1` | realized false alarm rate, target of 1 episodes per 1000 h |
| `실현율 2` | realized false alarm rate, target of 2 episodes per 1000 h |
| `실현율 4` | realized false alarm rate, target of 4 episodes per 1000 h |
| `오경보 0건 폴드 수` | number of folds without a false alarm |
| `이벤트 터빈-분기 제외` | without the ten turbine-quarters with a sustained field event |
| `임계값` | threshold |
| `전체` | all turbine-quarters |
| `제출본 규칙 @1` | threshold rule of the first version, target of one episode per 1000 h |
| `지연 Q1(일)` | delay of the first alarm, first quartile (days) |
| `지연 Q3(일)` | delay of the first alarm, third quartile (days) |
| `지연 중앙값(일)` | delay of the first alarm, median (days) |
| `첫 경보 시 저감(%) 중앙값` | median derating reached at the first alarm (%) |
| `최대` | maximum |
| `폴드별 오경보율 최소` | lowest false alarm rate of a fold |
| `표준` | standard design (scale from the whole validation quarter, evaluation on the test quarter) |
| `확장 격자, 목표 0.25` | extended threshold grid, target of 0.25 episodes per 1000 h |
| `확장 격자, 목표 0.5` | extended threshold grid, target of 0.5 episodes per 1000 h |
| `확장 격자, 목표 1` | extended threshold grid, target of 1 episodes per 1000 h |
| `확장 격자, 목표 2` | extended threshold grid, target of 2 episodes per 1000 h |
| `확장 격자, 목표 4` | extended threshold grid, target of 4 episodes per 1000 h |
| `후반부 평가` | scale and threshold from the first half of the validation quarter, evaluation on its second half |
