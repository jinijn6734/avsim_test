# 이 프로젝트에서 EGM 사용하기

2026-11-18 기준. 설치된 EGM 0.1.1의 7개 스킬을 현재 `team_07` 작업에 연결한 안내다.

이 프로젝트에서 Codex·EGM이 새로 작성하는 README 성격의 문서는 `README.egm.md`로 저장한다. 기존 `README.md`는 원본 안내·기존 결과 문서로 구분해 읽으며, EGM 문서를 작성할 때 덮어쓰지 않는다. `egm-bootstrap`에도 `target_filename=README.egm.md`를 지정한다.

이후 사용자가 1번인 v2.1 주행 호환성 정리를 선택했고, 구현 전에 과제 원본 문서의 지시사항과 필수 기능을 먼저 확인하도록 요청했다. 현재 기준은 [과제 요구사항 정리](../../ros2_ws/src/team_07/README.egm.md#과제-요구사항과-구현-선택)다. 아래 EGM 단계표는 기존 적용 이력이며, 문서 검토 회차를 구현의 선행 승인으로 추가하지 않는다.

1번 구현에서는 팀 내부 경로 코드·좌표, odom/IMU 좌표 처리, 카메라 QoS, 임시 ROS 설정을 반영했다. 변경된 계약은 [주행 코드 설명](../../ros2_ws/src/team_07/team_07/README.egm.md)과 [launch 설명](../../ros2_ws/src/team_07/launch/README.egm.md)에 갱신하고 `egm-drift-report` 방식으로 실제 코드와 대조한다. 아래의 초기 작업가설은 구현 전 기록이다. 전체 Goldfish 설계 심사를 수행했다고 표시하지 않는다.

## Elephant와 Goldfish의 역할

Elephant는 앞선 대화와 결정을 유지하는 주 작업자다. 이 프로젝트에서는 main을 먼저 구현한다는 결정, 사용자가 직접 학습한다는 원칙, 과제 버전 변경을 함께 고려한다.

Goldfish는 앞선 대화를 넘겨받지 않고 지정된 문서와 자료를 읽는 별도 작업자다. 문서를 처음 읽는 사람도 같은 뜻으로 이해하는지 확인하는 데 쓴다. 예를 들어 문서에 “기본 경로를 사용한다”만 쓰면, 어떤 코스와 좌표계를 뜻하는지 새 독자는 알 수 없다. 그 누락을 찾아 문서에 필요한 근거를 보완한다.

이번 bootstrap에서는 별도 작업자 3명에게 코드 조사 범위를 나누고 `fork_context=false`를 지정했다. 이것은 대화 이력을 넘기지 않는 설정이며, 파일시스템과 프로젝트 지침까지 격리됐다는 뜻은 아니다. 이 코드 조사는 이후 설계 문서에 수행할 Goldfish 설계 심사와 구분한다.

## 7개 스킬을 쓰는 시점

| 스킬 | 입력 → 결과 | 이 프로젝트에서의 용도 | 현재 진행 위치 |
|---|---|---|---|
| `egm-bootstrap` | 소스 폴더 → 폴더별 README | `team_07`의 주행·launch·오프라인 도구가 맡는 일을 설명 | README 4개 작성·내용 대조 완료 |
| `egm-drift-report` | 문서와 소스 → 차이 보고서 | 삭제된 경로 도우미, 오래된 센서 설명, 문서에 없는 동작 찾기 | 11월 17일 수행. 이번 새 README 대조 결과도 기록 |
| `egm-brainstorm` | 해결할 문제와 제약 → 검토된 개념 요약 | v2.1에 맞는 main 기본 주행 복구의 범위·선택지 정하기 | 아래 작업가설로 문제 정의 시작. Goldfish 검토 전 |
| `egm-draft` | 합의한 개념 요약 → 절별 설계 초안 | 센서 입력, 차로 유지, `decide()` 연결과 변경 파일 구체화 | 해결 방향 합의 후 시작 |
| `egm-review` | 설계 문서 → 단계별 검토 보고서 | 목적, 독자의 이해, 설계 타당성, 구현 준비 상태 확인 | 검토할 설계 초안이 준비된 뒤 시작 |
| `egm-review-loop` | 대상 문서·검토자·기준 → 반복 검토 결과 | README 또는 설계의 특정 부분을 검토하고 수정 후 재확인 | 새 패키지 README·검토자 2명·템플릿 기준을 제시했고 사용자 확인 대기 |
| `egm-resolve` | Goldfish 지적 목록 → 수정안·반론·보류 판단 | 타당한 지적은 문서 수정안으로 만들고 근거 없는 지적은 반박 | 실제 Goldfish 지적을 받은 뒤 시작 |

`review-loop`와 `resolve`는 `review` 안에서도 사용된다. 따라서 같은 문서를 세 스킬로 각각 처음부터 다시 심사할 필요는 없다. `drift-report`는 설계의 좋고 나쁨보다 **문서에 쓴 내용과 실제 코드가 같은지**를 본다.

현재 산출물은 [팀 패키지 설명](../../ros2_ws/src/team_07/README.egm.md), [주행 코드 설명](../../ros2_ws/src/team_07/team_07/README.egm.md), [launch 설명](../../ros2_ws/src/team_07/launch/README.egm.md), [오프라인 도구 설명](../../ros2_ws/src/team_07/tools/README.egm.md), [이번 차이 보고서](../../2026-11-18_DRIFT_REPORT.md)다.

```mermaid
flowchart TD
    A[현재 소스] --> B[bootstrap: 코드 설명서]
    B --> C[drift-report: 코드와 대조]
    D[다음에 해결할 문제] --> E[brainstorm: 범위와 방향 합의]
    E --> F[draft: 절별 설계 작성]
    F --> G[review: 단계별 설계 검토]
    G --> H[review-loop: 지적과 재검토]
    H --> I[resolve: 수정안 또는 반론]
    I -->|사용자가 다음 회차를 선택| H
    I --> J[설계 확정]
    J --> K[별도 구현 작업]
    K --> C
```

## 이번에 적용할 범위

bootstrap의 대상은 `ros2_ws/src/team_07/`이다. 폴더를 한 층씩 살펴본 결과 하위 폴더는 11개이며, 코드가 있는 문서화 대상은 패키지 루트·`team_07/`·`launch/`·`tools/`의 4곳이다. 테스트 전용 폴더와 모델·이미지·데이터 결과 폴더는 생성 대상에서 제외한다.

폴더 설명에는 다음 세 가지를 담는다.

- **Interface:** 다른 코드나 사용자가 무엇을 호출하고 어떤 값을 주고받는가. 예: `Driver.decide()`는 속도 m/s와 조향각 rad를 반환한다.
- **Invariants:** 현재 코드가 유지하는 조건은 무엇인가. 예: `tick()`은 조향각을 ±0.6 rad 안으로 제한한다.
- **Side Effects:** 호출하면 바깥 상태에 무엇이 바뀌는가. 예: `tick()`은 차량 명령을 발행하고, 경로 도우미는 출발 준비 중 시뮬레이터 리셋을 요청한다.

이 설명은 현재 코드의 계약이다. “추후 신호를 인식할 것”을 “현재 신호를 인식한다”로 쓰지 않는다. 실행 불가능한 의존성이 있으면 README의 실행 설명에 그 상태도 적는다.

## brainstorm의 첫 작업가설

제안 주제는 **v2.1에 맞는 main 기본 주행 복구**다. 기존 `team_07`에는 명령 발행 흐름이 있지만 삭제된 경로 도우미에 의존한다. 최신 `/odom`은 출발점 기준 휠 오도메트리이므로, 기존의 정답 위치 기반 추종 전제를 그대로 사용할 수 없다.

현재까지 확인된 조건은 다음과 같다.

- 고정 코스는 목적 경로를 정한다. main의 기본 주행을 먼저 만들고 sub를 같은 프로그램에 추가한다.
- 최종 팀 실행 진입점은 `ros2 launch team_07 drive.launch.py`이며 명령 발행 노드는 하나다.
- 최신 안내서는 코스 2,891 m, 제한 1,500 s, 카메라 RELIABLE·depth 1을 명시한다. AGENTS의 이전 수치와 충돌하는 지점은 이미 기록돼 있다.
- 기존 OpenCV 전처리와 YOLO 도구는 오프라인 경로다. 검출 결과를 현재 차량 제어에 연결한 상태로 가정하지 않는다.
- 학습 실행은 사용자가 담당한다. 이 EGM 작업의 산출물은 문서와 검토 결과다.

아직 정하지 않은 것은 **이번 설계의 완료 범위**다. 노드 실행·센서 연결을 복구하는 범위와 실제 차로 유지·신호 정지를 포함한 main 전체 범위는 필요한 결정과 검증이 다르다. 사용자의 답을 받아 범위를 좁힌 뒤 카메라·오도메트리·IMU의 역할과 성공 조건을 구체화한다. 새 조향 방식이나 최종 클래스 구성을 이번 문서에서 확정하지 않는다.

이 절은 검토 전 작업가설이다. `concepts_brief.md`나 `design_draft.md`가 완성됐다는 뜻은 아니다.

## 후속 대화에서 사용할 요청 예시

이 문구들은 실행 예시다. 실제로 설계 방향을 선택하고 승인한 기록은 별도로 남긴다.

| 원하는 작업 | 요청 예시 |
|---|---|
| 코드 설명 갱신 | `@Egm egm-bootstrap을 target_filename=README.egm.md로 적용해 ros2_ws/src/team_07의 EGM 문서를 현재 코드에 맞춰 갱신해줘.` |
| 설계 범위 정하기 | `@Egm egm-brainstorm으로 main 주행 복구의 목표와 완료 기준부터 정리하자.` |
| 합의 내용을 설계로 옮기기 | `@Egm egm-draft로 합의된 concepts_brief.md를 읽고 개요부터 작성해줘.` |
| 처음 읽는 관점에서 검토 | `@Egm egm-review로 design_draft.md를 단계별 검토하자.` |
| 특정 문서 개선 | `@Egm egm-review-loop로 ros2_ws/src/team_07/README.egm.md의 인터페이스·불변 조건·부작용을 코드와 대조하며 검토하자.` |
| 지적 처리 | `@Egm egm-resolve로 Goldfish 지적을 살펴보고 수정안과 반론의 근거를 보여줘.` |
| 구현 후 문서 확인 | `@Egm egm-drift-report로 수정된 설계 문서와 team_07 코드의 차이를 확인해줘.` |

## 단계 전환에 사용자 답이 필요한 이유

다음에는 새 패키지 EGM 문서를 대상으로 `review-loop`를 먼저 체험할 수 있다. 준비할 설정은 대상 `ros2_ws/src/team_07/README.egm.md` 전체, 검토자 `codebase_details`와 `structural`, 기준은 bootstrap의 README 템플릿이다. 코드 검토자는 이 문서가 연결한 소스·하위 설명서를 읽고, 구조 검토자는 같은 문서가 템플릿에 맞는지 본다. 과거 대화 기록은 검토 자료로 넘기지 않는다. 첫 회차의 실제 지적을 받으면 `resolve`에서 수정안과 반론을 다루며, 추가 회차는 그 결과를 본 뒤 정한다.

아래는 설치된 스킬의 명시적 절차다. 지금 모든 기능이 완료됐다고 표시하지 않고 다음 대화로 이어가는 이유다.

- [brainstorm 스킬](/home/jelly/.codex/plugins/cache/egm/egm/0.1.1/skills/egm-brainstorm/SKILL.md): “You MUST NOT spawn subagents until the user explicitly confirms readiness after reviewing the anchored working hypothesis.” 문제와 범위를 먼저 대화로 구체화하고, 작업가설 확인 후 설계 검토자를 호출한다.
- [draft 스킬](/home/jelly/.codex/plugins/cache/egm/egm/0.1.1/skills/egm-draft/SKILL.md): “Do not skip ahead without explicit consensus from the user to confirm we can proceed between steps.” 개요·기술 계획·대안·구현 계획을 절별로 확인한다.
- [review 스킬](/home/jelly/.codex/plugins/cache/egm/egm/0.1.1/skills/egm-review/SKILL.md): “If Step parameter was explicitly provided during invocation … bypass the interactive preset selection gate.” 검토 방식이 지정돼 있으면 그대로 따르고, 없으면 단계별·일괄 보고 등의 방식을 선택한다.
- [review-loop 스킬](/home/jelly/.codex/plugins/cache/egm/egm/0.1.1/skills/egm-review-loop/SKILL.md): “Display the consolidated plan (Target, Reviewers, and mapped Standards) and ask the user to confirm before proceeding.” 대상 문서와 검토 기준을 제시한 뒤 시작하며, 다음 검토 회차도 사용자 선택을 기다린다.
- [resolve 스킬](/home/jelly/.codex/plugins/cache/egm/egm/0.1.1/skills/egm-resolve/SKILL.md): “You must stop execution and go idle, waiting for the human developer to comment on/edit the artifact or reply in the chat.” 구체적인 지적과 수정안을 먼저 작성한 뒤 적용·유지·항목별 논의 중 무엇을 할지 확인한다.

현재 사용자의 “모든 스킬 적용” 요청은 7개 스킬을 이 프로젝트의 흐름에 연결하는 범위다. 아직 제시하지 않은 설계안이나 수정안까지 사용자가 승인했다고 기록하지 않는다. 프로젝트 지침에 따라 한국어와 Markdown을 사용하고, 문서 작업 때문에 테스트·빌드·학습·시뮬레이션을 실행하지 않는다.
